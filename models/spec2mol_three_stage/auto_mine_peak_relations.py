from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.spec2mol_three_stage.dataset import Stage2Dataset, stage2_collate_fn
from models.spec2mol_three_stage.split_utils import deterministic_train_val_test_indices
from models.spec2mol_three_stage.stage3_evaluate import (
    build_multispectra_list,
    load_stage3_model,
    resolve_spectra_modalities,
)

RDLogger.DisableLog("rdApp.*")


SMARTS_FG: dict[str, str] = {
    "alcohol_oh": "[OX2H][#6]",
    "phenol_oh": "[OX2H][c]",
    "carboxylic_acid": "[CX3](=O)[OX2H1]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "ester": "[CX3](=O)[OX2][#6]",
    "ether": "[OD2]([#6])[#6]",
    "amide": "[NX3][CX3](=O)[#6]",
    "amine_primary": "[NX3;H2;!$(NC=O)]",
    "amine_secondary": "[NX3;H1;!$(NC=O)]",
    "amine_tertiary": "[NX3;H0;!$(NC=O)]",
    "nitrile": "[CX2]#N",
    "alkene": "C=C",
    "alkyne": "C#C",
    "aromatic_ring": "a1aaaaa1",
    "halide": "[F,Cl,Br,I]",
    "thioether": "[#16X2]([#6])[#6]",
    "sulfone": "[SX4](=O)(=O)",
    "imine": "[CX3]=[NX2]",
}


@dataclass
class Relation:
    relation_id: str
    fg: str
    graph_code: int
    position_m: int
    spec_code: int
    npmi: float
    count: int
    p_top_fg: float
    mean_peak_height: float
    mean_fwhm: float
    shape_class: str
    wavenumber_start: float
    wavenumber_end: float
    phi: float
    relation_score: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auto-mine peak-rich graph-token vs spectrum-token relations with multi-case panels")
    p.add_argument("--stage2_ckpt", type=str, required=True)
    p.add_argument("--stage3_ckpt", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--mol_token_cache_path", type=str, required=True)
    p.add_argument("--interpret_dir", type=str, required=True)
    p.add_argument("--spectra_modalities", type=str, default="ir")
    p.add_argument("--spectra_col", type=str, default="ir")
    p.add_argument("--smiles_col", type=str, default="smiles")

    p.add_argument("--target_fgs", type=str, default="alkyne,nitrile,amine_primary,alcohol_oh")
    p.add_argument("--top_relations_per_fg", type=int, default=2)

    p.add_argument("--min_count", type=int, default=40)
    p.add_argument("--min_npmi", type=float, default=0.35)
    p.add_argument("--min_fg_prob", type=float, default=0.65)
    p.add_argument("--min_peak_height", type=float, default=2.0)
    p.add_argument("--min_spec_freq", type=int, default=30)
    p.add_argument("--allow_flat_shape", action="store_true")

    p.add_argument("--max_cases_per_relation", type=int, default=6)
    p.add_argument("--min_cases_per_relation", type=int, default=3)
    p.add_argument("--require_peak_case", action="store_true", default=True)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--wn_min", type=float, default=500.0)
    p.add_argument("--wn_step", type=float, default=1.0)
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


def _parse_target_fgs(value: str) -> list[str]:
    out = []
    seen = set()
    for x in str(value).split(","):
        fg = x.strip()
        if not fg:
            continue
        if fg not in SMARTS_FG:
            continue
        if fg in seen:
            continue
        seen.add(fg)
        out.append(fg)
    return out


def _patch_metrics(p: np.ndarray) -> tuple[float, float, int]:
    p = np.asarray(p, dtype=np.float64)
    med = float(np.median(p))
    std = float(np.std(p) + 1e-8)
    pmax = float(np.max(p))
    pmin = float(np.min(p))
    rng = pmax - pmin
    peak_over_median = pmax - med

    # Include boundary peaks for short patches where maxima often sit at edges.
    n_peak = 0
    if p.size >= 2:
        if p[0] > p[1] and p[0] > med + 0.5 * std:
            n_peak += 1
        if p[-1] > p[-2] and p[-1] > med + 0.5 * std:
            n_peak += 1
    if p.size >= 3:
        inner = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:])
        loc = np.where(inner)[0] + 1
        n_peak += int(sum(1 for i in loc if p[i] > med + 0.5 * std))

    return float(rng), float(peak_over_median), int(n_peak)


def load_dataset_and_split(args: argparse.Namespace, stage3_ckpt: dict, stage2_ckpt: dict):
    payload = torch.load(args.mol_token_cache_path, map_location="cpu")
    mol_token_variants = payload.get("mol_token_variants", None)
    if mol_token_variants is None:
        legacy_tokens = payload["mol_tokens"]
        mol_token_variants = [[t] for t in legacy_tokens]

    df = pd.read_pickle(args.data_path)
    max_pairs = stage3_ckpt["args"].get("max_pairs", None)
    if max_pairs is not None:
        df = df.iloc[: int(max_pairs)].reset_index(drop=True)
        mol_token_variants = mol_token_variants[: len(df)]

    selected_modalities = resolve_spectra_modalities(args, stage3_ckpt, df)
    spectra_list = build_multispectra_list(df, selected_modalities)

    mean = np.asarray(stage3_ckpt["meta"]["spec_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(stage3_ckpt["meta"]["spec_std"], dtype=np.float32).reshape(-1)
    spectra_preprocess = str(stage3_ckpt["meta"].get("spectra_preprocess", "log1p_only"))

    dataset = Stage2Dataset(
        spectra_list=spectra_list,
        mol_token_variants=mol_token_variants,
        mean=mean,
        std=std,
        spectra_preprocess=spectra_preprocess,
        augment_seed=int(stage3_ckpt["meta"].get("seed", 42)),
        spectra_point_perturb_ratio=0.0,
    )
    dataset.set_randomized(False)

    train_ratio = float(stage3_ckpt["meta"].get("train_ratio", stage2_ckpt["args"].get("train_ratio", 0.9)))
    val_ratio = float(stage3_ckpt["meta"].get("val_ratio", stage2_ckpt["args"].get("val_ratio", 0.05)))
    seed = int(stage3_ckpt["meta"].get("seed", stage2_ckpt["args"].get("seed", 42)))
    _, _, test_indices = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    spec_len = int(dataset[test_indices[0]]["spectra"].shape[-1])
    patch_len = int(stage2_ckpt["args"]["spec_patch_len"])
    num_modalities = int(stage2_ckpt["meta"].get("num_modalities", 1))
    padded_len = ((spec_len + patch_len - 1) // patch_len) * patch_len
    num_patches = padded_len // patch_len

    return dataset, df, test_indices, patch_len, num_patches, num_modalities


def pick_relations(args: argparse.Namespace) -> list[Relation]:
    base = Path(args.interpret_dir)
    npmi = pd.read_csv(base / "npmi_table.csv")
    gp = pd.read_csv(base / "graph_code_profile.csv")
    sp = pd.read_csv(base / "spec_code_profile.csv")

    merged = npmi.merge(
        gp[["graph_code", "top_FG", "p_top_FG", "freq"]],
        on="graph_code",
        how="left",
    )
    merged = merged.merge(
        sp[["position_m", "spec_code", "freq", "mean_peak_height", "mean_fwhm", "shape_class"]].rename(
            columns={"freq": "spec_freq"}
        ),
        on=["position_m", "spec_code"],
        how="left",
    )

    phi_path = base / "attention_phi.csv"
    if phi_path.exists():
        phi_df = pd.read_csv(phi_path, index_col=0)
        phi_vals = []
        for row in merged.itertuples(index=False):
            g = int(row.graph_code)
            m = int(row.position_m)
            col = str(m)
            if g in phi_df.index and col in phi_df.columns:
                phi_vals.append(float(phi_df.loc[g, col]))
            else:
                phi_vals.append(float("nan"))
        merged["phi"] = np.asarray(phi_vals, dtype=np.float64)
    else:
        merged["phi"] = np.nan

    target_fgs = _parse_target_fgs(args.target_fgs)
    if len(target_fgs) > 0:
        merged = merged[merged["top_FG"].isin(target_fgs)]

    merged = merged[
        (merged["count"] >= int(args.min_count))
        & (merged["npmi"] >= float(args.min_npmi))
        & (merged["p_top_FG"] >= float(args.min_fg_prob))
        & (merged["spec_freq"] >= int(args.min_spec_freq))
        & (merged["mean_peak_height"] >= float(args.min_peak_height))
    ]
    if not args.allow_flat_shape:
        merged = merged[merged["shape_class"] != "flat_or_weak"]

    if merged.empty:
        return []

    phi = merged["phi"].to_numpy(dtype=np.float64)
    if np.all(np.isnan(phi)):
        phi_norm = np.zeros_like(phi)
    else:
        vmin = np.nanmin(phi)
        vmax = np.nanmax(phi)
        if vmax - vmin <= 1e-12:
            phi_norm = np.zeros_like(phi)
        else:
            phi_norm = (np.nan_to_num(phi, nan=vmin) - vmin) / (vmax - vmin)

    merged["relation_score"] = (
        merged["npmi"].to_numpy(dtype=np.float64)
        + 0.20 * np.log1p(merged["mean_peak_height"].to_numpy(dtype=np.float64))
        + 0.10 * phi_norm
    )

    rels: list[Relation] = []
    for fg, group in merged.groupby("top_FG"):
        g2 = group.sort_values(["relation_score", "npmi", "count"], ascending=[False, False, False])
        g2 = g2.head(int(args.top_relations_per_fg))
        for r in g2.itertuples(index=False):
            rel_id = f"{fg}_g{int(r.graph_code)}_m{int(r.position_m)}_s{int(r.spec_code)}"
            rels.append(
                Relation(
                    relation_id=rel_id,
                    fg=str(fg),
                    graph_code=int(r.graph_code),
                    position_m=int(r.position_m),
                    spec_code=int(r.spec_code),
                    npmi=float(r.npmi),
                    count=int(r.count),
                    p_top_fg=float(r.p_top_FG),
                    mean_peak_height=float(r.mean_peak_height),
                    mean_fwhm=float(r.mean_fwhm),
                    shape_class=str(r.shape_class),
                    wavenumber_start=float(r.wavenumber_start),
                    wavenumber_end=float(r.wavenumber_end),
                    phi=float(r.phi) if not np.isnan(r.phi) else float("nan"),
                    relation_score=float(r.relation_score),
                )
            )

    rels = sorted(rels, key=lambda x: x.relation_score, reverse=True)
    return rels


def fg_presence_for_split(df: pd.DataFrame, test_indices: list[int], smiles_col: str, fgs: list[str]) -> dict[str, np.ndarray]:
    out = {fg: np.zeros((len(test_indices),), dtype=np.bool_) for fg in fgs}
    patterns = {fg: Chem.MolFromSmarts(SMARTS_FG[fg]) for fg in fgs}
    for i, idx in enumerate(test_indices):
        smi = str(df.iloc[idx][smiles_col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for fg in fgs:
            patt = patterns[fg]
            if patt is not None and mol.HasSubstructMatch(patt):
                out[fg][i] = True
    return out


def collect_cases(
    model,
    dataset: Stage2Dataset,
    df: pd.DataFrame,
    test_indices: list[int],
    relations: list[Relation],
    patch_len: int,
    num_patches: int,
    num_modalities: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, list[dict]]:
    if len(relations) == 0:
        return {}

    rel_map = {r.relation_id: r for r in relations}
    by_fg = {}
    for r in relations:
        by_fg.setdefault(r.fg, []).append(r.relation_id)

    fg_presence = fg_presence_for_split(df, test_indices, args.smiles_col, list(by_fg.keys()))

    special = model.special_tokens
    k_g = int(model.translator.config.vocab_size - special.offset)
    out = {r.relation_id: [] for r in relations}

    subset = Subset(dataset, test_indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda b: stage2_collate_fn(b, pad_id=special.pad_id),
    )

    ptr = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            spectra = batch["spectra"].to(device)
            labels = batch["labels"].to(device)
            target_ids = batch["target_ids"].cpu().numpy()
            clean = batch["clean_spectra"].cpu().numpy()

            enc_hidden, enc_mask = model.spectra_vqvae.encode(spectra)
            z_q, indices, _ = model.spectra_vqvae.quantize(enc_hidden, enc_mask)
            if indices.dim() == 3:
                spec_idx = indices[:, :, 0]
            else:
                spec_idx = indices
            spec_idx_np = spec_idx.cpu().numpy().astype(np.int32)

            if model.encoder_input_mode == "vq_proj":
                inputs_embeds = model.vq_projector(z_q)
            else:
                if indices.dim() == 3:
                    inputs_embeds = model.vq_id_embedding(indices).sum(dim=-2)
                else:
                    inputs_embeds = model.vq_id_embedding(indices)

            enc_outputs = model.translator.model.encoder(
                inputs_embeds=inputs_embeds,
                attention_mask=enc_mask,
                return_dict=True,
            )
            out_attn = model.translator(
                encoder_outputs=enc_outputs,
                attention_mask=enc_mask,
                labels=labels,
                output_attentions=True,
                return_dict=True,
            )
            cross_last = out_attn.cross_attentions[-1].mean(dim=1).cpu().numpy()

            bsz = clean.shape[0]
            l = clean.shape[-1]
            padded_len = num_patches * patch_len
            if l < padded_len:
                clean_pad = np.pad(clean, ((0, 0), (0, 0), (0, padded_len - l)), mode="constant")
            else:
                clean_pad = clean[..., :padded_len]
            patches = clean_pad.reshape(bsz, num_modalities, num_patches, patch_len)

            for i in range(bsz):
                test_pos = ptr + i
                global_idx = test_indices[test_pos]
                smi = str(df.iloc[global_idx][args.smiles_col])

                toks = target_ids[i]
                valid = (toks >= special.offset) & (toks < special.offset + k_g)
                g_seq = (toks[valid] - special.offset).astype(np.int32)
                pos_map: dict[int, list[int]] = {}
                for dec_pos, g in enumerate(g_seq.tolist()):
                    pos_map.setdefault(int(g), []).append(int(dec_pos))

                srow = spec_idx_np[i].reshape(num_modalities, num_patches)[0]
                attn_i = cross_last[i]

                for fg, rel_ids in by_fg.items():
                    if not fg_presence[fg][test_pos]:
                        continue
                    for rel_id in rel_ids:
                        rel = rel_map[rel_id]
                        if rel.graph_code not in pos_map:
                            continue
                        if int(srow[rel.position_m]) != rel.spec_code:
                            continue

                        patch_vec = patches[i, 0, rel.position_m].astype(np.float64, copy=False)
                        rng, peak_over_median, peak_count = _patch_metrics(patch_vec)

                        pos_arr = np.asarray(pos_map[rel.graph_code], dtype=np.int32)
                        pos_arr = pos_arr[pos_arr < attn_i.shape[0]]
                        if pos_arr.size == 0:
                            vec = attn_i.mean(axis=0)
                        else:
                            vec = attn_i[pos_arr].mean(axis=0)
                        attn_m = vec.reshape(num_modalities, num_patches).mean(axis=0)
                        attn_at_m = float(attn_m[rel.position_m])
                        attn_rank = int((attn_m > attn_at_m).sum() + 1)
                        attn_rank_ratio = float(attn_rank / float(attn_m.shape[0]))

                        visual_score = (
                            1.0 * rng
                            + 1.0 * peak_over_median
                            + 0.20 * float(peak_count)
                            + 0.15 * attn_at_m
                            - 0.25 * attn_rank_ratio
                        )

                        out[rel_id].append(
                            {
                                "relation_id": rel_id,
                                "global_idx": int(global_idx),
                                "smiles": smi,
                                "patch_range": float(rng),
                                "patch_peak_over_median": float(peak_over_median),
                                "patch_peak_count": int(peak_count),
                                "attn_at_m": attn_at_m,
                                "attn_rank": int(attn_rank),
                                "attn_rank_ratio": attn_rank_ratio,
                                "visual_score": float(visual_score),
                                "patch_values": patch_vec.copy(),
                            }
                        )

            ptr += bsz

    for rel_id in out:
        out[rel_id] = sorted(out[rel_id], key=lambda x: x["visual_score"], reverse=True)
    return out


def pick_cases_for_each_relation(
    case_pool: dict[str, list[dict]],
    max_cases: int,
    require_peak_case: bool,
) -> dict[str, list[dict]]:
    selected: dict[str, list[dict]] = {}
    for rel_id, rows in case_pool.items():
        if len(rows) == 0:
            selected[rel_id] = []
            continue

        uniq = []
        seen = set()
        for r in rows:
            idx = int(r["global_idx"])
            if idx in seen:
                continue
            seen.add(idx)
            uniq.append(r)

        if require_peak_case:
            peak_rows = [r for r in uniq if int(r["patch_peak_count"]) > 0]
            if len(peak_rows) > 0:
                uniq = peak_rows + [r for r in uniq if int(r["patch_peak_count"]) <= 0]

        selected[rel_id] = uniq[: int(max_cases)]
    return selected


def make_relation_panel(
    out_png: Path,
    relation: Relation,
    cases: list[dict],
    df: pd.DataFrame,
    spectra_col: str,
    patch_len: int,
    wn_min: float,
    wn_step: float,
) -> None:
    if len(cases) == 0:
        return

    n = len(cases)
    fig, axes = plt.subplots(nrows=n, ncols=3, figsize=(15, 3.8 * n), squeeze=False)

    for i, row in enumerate(cases):
        global_idx = int(row["global_idx"])
        raw = np.asarray(df.iloc[global_idx][spectra_col], dtype=np.float64).reshape(-1)
        y = np.log1p(np.clip(raw, a_min=0.0, a_max=None))
        x = wn_min + np.arange(y.shape[0]) * wn_step

        m = int(relation.position_m)
        l0 = m * patch_len
        l1 = min((m + 1) * patch_len, y.shape[0])

        ax0 = axes[i, 0]
        ax0.plot(x, y, lw=1.0, color="#1f77b4")
        ax0.axvspan(x[l0], x[l1 - 1], color="#ff7f0e", alpha=0.25)
        ax0.set_ylabel("log1p")
        ax0.set_title(f"idx={global_idx} | score={row['visual_score']:.3f}")
        ax0.grid(alpha=0.2)

        ax1 = axes[i, 1]
        p = np.asarray(row["patch_values"], dtype=np.float64)
        px = wn_min + np.arange(m * patch_len, (m + 1) * patch_len) * wn_step
        ax1.plot(px, p, lw=1.8, color="#2ca02c")
        ax1.set_title(
            f"patch range={row['patch_range']:.3f}, peak={row['patch_peak_over_median']:.3f}, "
            f"npeak={int(row['patch_peak_count'])}"
        )
        ax1.grid(alpha=0.2)

        ax2 = axes[i, 2]
        smi = str(row["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            img = Draw.MolToImage(mol, size=(300, 220))
            ax2.imshow(img)
            ax2.axis("off")
            ax2.set_title(f"SMILES: {smi[:42]}")
        else:
            ax2.text(0.02, 0.5, f"SMILES parse failed\n{smi}", fontsize=10)
            ax2.axis("off")

    axes[-1, 0].set_xlabel("wavenumber")
    axes[-1, 1].set_xlabel("wavenumber")

    fig.suptitle(
        f"Relation {relation.relation_id} | NPMI={relation.npmi:.3f}, count={relation.count}, "
        f"peak_h={relation.mean_peak_height:.3f}, phi={relation.phi:.4f}",
        fontsize=12,
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_dir = out_dir / "relation_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stage3_ckpt, stage2_ckpt, _ = load_stage3_model(args.stage3_ckpt, args.stage2_ckpt, device)
    try:
        model.translator.set_attn_implementation("eager")
    except Exception:
        model.translator.config._attn_implementation = "eager"

    relations = pick_relations(args)
    if len(relations) == 0:
        raise RuntimeError("No peak-rich relations found under current thresholds. Try relaxing --min_peak_height or --min_npmi.")

    dataset, df, test_indices, patch_len, num_patches, num_modalities = load_dataset_and_split(args, stage3_ckpt, stage2_ckpt)

    case_pool = collect_cases(
        model=model,
        dataset=dataset,
        df=df,
        test_indices=test_indices,
        relations=relations,
        patch_len=patch_len,
        num_patches=num_patches,
        num_modalities=num_modalities,
        args=args,
        device=device,
    )

    selected = pick_cases_for_each_relation(
        case_pool=case_pool,
        max_cases=args.max_cases_per_relation,
        require_peak_case=bool(args.require_peak_case),
    )

    rel_rows = []
    all_cases_rows = []
    sel_cases_rows = []
    dropped_rows = []

    for rel in relations:
        pool = case_pool.get(rel.relation_id, [])
        sel = selected.get(rel.relation_id, [])

        rel_rows.append(
            {
                "relation_id": rel.relation_id,
                "fg": rel.fg,
                "graph_code": rel.graph_code,
                "position_m": rel.position_m,
                "spec_code": rel.spec_code,
                "npmi": rel.npmi,
                "count": rel.count,
                "p_top_fg": rel.p_top_fg,
                "mean_peak_height": rel.mean_peak_height,
                "mean_fwhm": rel.mean_fwhm,
                "shape_class": rel.shape_class,
                "phi": rel.phi,
                "relation_score": rel.relation_score,
                "wavenumber_start": rel.wavenumber_start,
                "wavenumber_end": rel.wavenumber_end,
                "pool_case_count": len(pool),
                "selected_case_count": len(sel),
            }
        )

        if len(sel) < int(args.min_cases_per_relation):
            dropped_rows.append(
                {
                    "relation_id": rel.relation_id,
                    "fg": rel.fg,
                    "selected_case_count": len(sel),
                    "reason": f"selected cases < min_cases_per_relation({int(args.min_cases_per_relation)})",
                }
            )
            continue

        for r in pool:
            all_cases_rows.append(
                {
                    "relation_id": rel.relation_id,
                    "global_idx": r["global_idx"],
                    "smiles": r["smiles"],
                    "patch_range": r["patch_range"],
                    "patch_peak_over_median": r["patch_peak_over_median"],
                    "patch_peak_count": r["patch_peak_count"],
                    "attn_at_m": r["attn_at_m"],
                    "attn_rank": r["attn_rank"],
                    "attn_rank_ratio": r["attn_rank_ratio"],
                    "visual_score": r["visual_score"],
                }
            )

        for r in sel:
            sel_cases_rows.append(
                {
                    "relation_id": rel.relation_id,
                    "global_idx": r["global_idx"],
                    "smiles": r["smiles"],
                    "patch_range": r["patch_range"],
                    "patch_peak_over_median": r["patch_peak_over_median"],
                    "patch_peak_count": r["patch_peak_count"],
                    "attn_at_m": r["attn_at_m"],
                    "attn_rank": r["attn_rank"],
                    "attn_rank_ratio": r["attn_rank_ratio"],
                    "visual_score": r["visual_score"],
                }
            )

        if len(sel) > 0:
            make_relation_panel(
                out_png=panel_dir / f"{rel.relation_id}.png",
                relation=rel,
                cases=sel,
                df=df,
                spectra_col=args.spectra_col,
                patch_len=patch_len,
                wn_min=args.wn_min,
                wn_step=args.wn_step,
            )

    rel_df = pd.DataFrame(rel_rows)
    if not rel_df.empty:
        rel_df = rel_df.sort_values("relation_score", ascending=False)
        rel_df.to_csv(out_dir / "relations_selected.csv", index=False)
    else:
        pd.DataFrame(columns=["relation_id"]).to_csv(out_dir / "relations_selected.csv", index=False)

    pd.DataFrame(all_cases_rows).to_csv(out_dir / "cases_all.csv", index=False)
    pd.DataFrame(sel_cases_rows).to_csv(out_dir / "cases_selected.csv", index=False)
    pd.DataFrame(dropped_rows).to_csv(out_dir / "relations_dropped.csv", index=False)

    with open(out_dir / "relations_selected.json", "w", encoding="utf-8") as f:
        json.dump(rel_rows, f, indent=2)

    print("=== Auto peak-relation mining done ===")
    print(f"relations(total): {len(rel_rows)}")
    print(f"relations(kept): {int((rel_df['selected_case_count'] >= int(args.min_cases_per_relation)).sum()) if not rel_df.empty else 0}")
    print(f"selected cases(total in kept groups): {len(sel_cases_rows)}")
    print(f"panel dir: {panel_dir}")


if __name__ == "__main__":
    main()
