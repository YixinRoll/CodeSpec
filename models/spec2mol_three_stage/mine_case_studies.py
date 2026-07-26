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


SMARTS_FG = {
    "amine_primary": "[NX3;H2;!$(NC=O)]",
    "nitrile": "[CX2]#N",
    "alkyne": "C#C",
    "alcohol_oh": "[OX2H][#6]",
}


@dataclass
class CaseDef:
    case_id: str
    fg: str
    graph_code: int
    position_m: int
    spec_code: int
    npmi: float
    count: int
    wn_start: float
    wn_end: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mine and visualize strong interpretability case studies")
    p.add_argument("--stage2_ckpt", type=str, required=True)
    p.add_argument("--stage3_ckpt", type=str, required=True)
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--mol_token_cache_path", type=str, required=True)
    p.add_argument("--interpret_dir", type=str, required=True)
    p.add_argument("--spectra_modalities", type=str, default="ir")
    p.add_argument("--spectra_col", type=str, default="ir")
    p.add_argument("--smiles_col", type=str, default="smiles")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--min_count", type=int, default=50)
    p.add_argument("--min_npmi", type=float, default=0.45)
    p.add_argument("--min_fg_prob", type=float, default=0.7)
    p.add_argument("--target_fgs", type=str, default="amine_primary,nitrile,alkyne")
    p.add_argument("--top_cases", type=int, default=3)
    p.add_argument("--wn_min", type=float, default=500.0)
    p.add_argument("--wn_step", type=float, default=1.0)
    p.add_argument("--out_dir", type=str, required=True)
    return p.parse_args()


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

    return dataset, df, test_indices, patch_len, num_patches, num_modalities, spec_len


def pick_case_defs(args: argparse.Namespace) -> list[CaseDef]:
    interp_dir = Path(args.interpret_dir)
    npmi = pd.read_csv(interp_dir / "npmi_table.csv")
    gp = pd.read_csv(interp_dir / "graph_code_profile.csv")
    target_fgs = [x.strip() for x in str(args.target_fgs).split(",") if x.strip()]

    merged = npmi.merge(gp[["graph_code", "top_FG", "p_top_FG", "freq"]], on="graph_code", how="left")
    merged = merged[
        (merged["count"] >= args.min_count)
        & (merged["npmi"] >= args.min_npmi)
        & (merged["p_top_FG"] >= args.min_fg_prob)
    ].copy()

    out: list[CaseDef] = []
    for fg in target_fgs:
        c = merged[merged["top_FG"] == fg].sort_values(["npmi", "count"], ascending=[False, False])
        if c.empty:
            continue
        r = c.iloc[0]
        out.append(
            CaseDef(
                case_id=f"{fg}_g{int(r['graph_code'])}_m{int(r['position_m'])}_s{int(r['spec_code'])}",
                fg=fg,
                graph_code=int(r["graph_code"]),
                position_m=int(r["position_m"]),
                spec_code=int(r["spec_code"]),
                npmi=float(r["npmi"]),
                count=int(r["count"]),
                wn_start=float(r["wavenumber_start"]),
                wn_end=float(r["wavenumber_end"]),
            )
        )

    out = sorted(out, key=lambda x: x.npmi, reverse=True)[: int(args.top_cases)]
    return out


def compute_fg_presence(df: pd.DataFrame, indices: list[int], smiles_col: str, fgs: list[str]) -> dict[str, np.ndarray]:
    patterns = {fg: Chem.MolFromSmarts(SMARTS_FG[fg]) for fg in fgs}
    out = {fg: np.zeros((len(indices),), dtype=np.bool_) for fg in fgs}
    for i, global_idx in enumerate(indices):
        smi = str(df.iloc[global_idx][smiles_col])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for fg in fgs:
            patt = patterns[fg]
            if patt is not None and mol.HasSubstructMatch(patt):
                out[fg][i] = True
    return out


def mine_matches(
    model,
    dataset: Stage2Dataset,
    df: pd.DataFrame,
    test_indices: list[int],
    case_defs: list[CaseDef],
    patch_len: int,
    num_patches: int,
    num_modalities: int,
    args: argparse.Namespace,
    device: torch.device,
):
    special = model.special_tokens
    k_g = int(model.translator.config.vocab_size - special.offset)

    fg_presence = compute_fg_presence(df, test_indices, args.smiles_col, [c.fg for c in case_defs])

    matches = {c.case_id: [] for c in case_defs}
    patch_sum = {c.case_id: np.zeros((patch_len,), dtype=np.float64) for c in case_defs}
    patch_cnt = {c.case_id: 0 for c in case_defs}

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
            target_ids = batch["target_ids"].cpu().numpy()
            clean = batch["clean_spectra"].cpu().numpy()

            enc_hidden, enc_mask = model.spectra_vqvae.encode(spectra)
            _, indices, _ = model.spectra_vqvae.quantize(enc_hidden, enc_mask)
            if indices.dim() == 3:
                spec_idx = indices[:, :, 0]
            else:
                spec_idx = indices
            spec_idx = spec_idx.cpu().numpy().astype(np.int32)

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

                toks = target_ids[i]
                valid = (toks >= special.offset) & (toks < special.offset + k_g)
                g_seq = (toks[valid] - special.offset).astype(np.int32)
                gset = set(g_seq.tolist())

                srow = spec_idx[i].reshape(num_modalities, num_patches)[0]

                for c in case_defs:
                    if not fg_presence[c.fg][test_pos]:
                        continue
                    if c.graph_code not in gset:
                        continue
                    if int(srow[c.position_m]) != c.spec_code:
                        continue

                    pvec = patches[i, 0, c.position_m]
                    score = float(np.max(pvec) - np.min(pvec))
                    matches[c.case_id].append(
                        {
                            "global_idx": int(global_idx),
                            "smiles": str(df.iloc[global_idx][args.smiles_col]),
                            "score": score,
                        }
                    )
                    patch_sum[c.case_id] += pvec
                    patch_cnt[c.case_id] += 1

            ptr += bsz

    for cid in matches:
        matches[cid] = sorted(matches[cid], key=lambda x: x["score"], reverse=True)

    patch_mean = {}
    for cid in patch_sum:
        if patch_cnt[cid] > 0:
            patch_mean[cid] = patch_sum[cid] / float(patch_cnt[cid])
        else:
            patch_mean[cid] = np.zeros((patch_len,), dtype=np.float64)

    return matches, patch_mean, patch_cnt


def compute_attention_for_case(
    model,
    sample: dict[str, torch.Tensor],
    graph_code: int,
    num_patches: int,
    num_modalities: int,
) -> np.ndarray:
    special = model.special_tokens
    spectra = sample["spectra"].unsqueeze(0).to(next(model.parameters()).device)
    labels = sample["mol_tokens"].unsqueeze(0).to(next(model.parameters()).device)

    with torch.no_grad():
        enc_hidden, enc_mask = model.spectra_vqvae.encode(spectra)
        z_q, indices, _ = model.spectra_vqvae.quantize(enc_hidden, enc_mask)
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
        out = model.translator(
            encoder_outputs=enc_outputs,
            attention_mask=enc_mask,
            labels=labels,
            output_attentions=True,
            return_dict=True,
        )
        attn = out.cross_attentions[-1][0].mean(dim=0).cpu().numpy()

    toks = sample["mol_tokens"].cpu().numpy()
    valid = (toks >= special.offset) & (toks < special.offset + (model.translator.config.vocab_size - special.offset))
    g_seq = (toks[valid] - special.offset).astype(np.int32)
    pos = np.where(g_seq == int(graph_code))[0]
    if pos.size == 0:
        vec = attn.mean(axis=0)
    else:
        pos = pos[pos < attn.shape[0]]
        if pos.size == 0:
            vec = attn.mean(axis=0)
        else:
            vec = attn[pos].mean(axis=0)

    mvec = vec.reshape(num_modalities, num_patches).mean(axis=0)
    return mvec


def plot_case(
    out_png: Path,
    case_def: CaseDef,
    sample_entry: dict,
    sample: dict[str, torch.Tensor],
    patch_template: np.ndarray,
    attention_m: np.ndarray,
    patch_len: int,
    wn_min: float,
    wn_step: float,
):
    raw = np.asarray(sample_entry["raw_ir"], dtype=np.float64).reshape(-1)
    y = np.log1p(np.clip(raw, a_min=0.0, a_max=None))
    x = wn_min + np.arange(y.shape[0]) * wn_step

    m = case_def.position_m
    l0 = m * patch_len
    l1 = min((m + 1) * patch_len, y.shape[0])

    clean = sample["clean_spectra"].numpy()[0]
    pad_len = ((clean.shape[0] + patch_len - 1) // patch_len) * patch_len
    if clean.shape[0] < pad_len:
        clean_pad = np.pad(clean, (0, pad_len - clean.shape[0]), mode="constant")
    else:
        clean_pad = clean
    patch = clean_pad[m * patch_len : (m + 1) * patch_len]
    patch_x = wn_min + np.arange(m * patch_len, (m + 1) * patch_len) * wn_step

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.2, 1.0])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x, y, lw=1.1, color="#1f77b4")
    ax1.axvspan(x[l0], x[l1 - 1], color="#ff7f0e", alpha=0.25)
    ax1.set_title(
        f"{case_def.fg} | g={case_def.graph_code}, m={case_def.position_m}, s={case_def.spec_code} | "
        f"NPMI={case_def.npmi:.3f}, count={case_def.count}"
    )
    ax1.set_ylabel("log1p(intensity)")
    ax1.grid(alpha=0.2)

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(patch_x, patch, lw=1.8, color="#2ca02c", label="sample patch")
    ax2.plot(patch_x, patch_template, lw=1.6, color="#d62728", label="token template")
    ax2.set_ylabel("normalized value")
    ax2.set_title("Local shape in matched patch")
    ax2.legend(loc="best", frameon=False)
    ax2.grid(alpha=0.2)

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(np.arange(attention_m.shape[0]), attention_m, lw=1.3, color="#9467bd")
    ax3.axvline(case_def.position_m, color="#ff7f0e", ls="--", lw=1.2)
    ax3.set_xlabel("patch position m")
    ax3.set_ylabel("attn")
    ax3.set_title("Cross-attention over patches (target graph token)")
    ax3.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stage3_ckpt, stage2_ckpt, _ = load_stage3_model(args.stage3_ckpt, args.stage2_ckpt, device)
    try:
        model.translator.set_attn_implementation("eager")
    except Exception:
        model.translator.config._attn_implementation = "eager"

    dataset, df, test_indices, patch_len, num_patches, num_modalities, _ = load_dataset_and_split(
        args, stage3_ckpt, stage2_ckpt
    )

    case_defs = pick_case_defs(args)
    if len(case_defs) == 0:
        raise RuntimeError("No case definitions found under current thresholds.")

    matches, patch_mean, patch_cnt = mine_matches(
        model=model,
        dataset=dataset,
        df=df,
        test_indices=test_indices,
        case_defs=case_defs,
        patch_len=patch_len,
        num_patches=num_patches,
        num_modalities=num_modalities,
        args=args,
        device=device,
    )

    rows = []
    for c in case_defs:
        c_matches = matches[c.case_id]
        top = c_matches[0] if len(c_matches) > 0 else None
        top_global = int(top["global_idx"]) if top is not None else -1
        top_smiles = str(top["smiles"]) if top is not None else ""
        top_score = float(top["score"]) if top is not None else float("nan")

        rows.append(
            {
                "case_id": c.case_id,
                "fg": c.fg,
                "graph_code": c.graph_code,
                "position_m": c.position_m,
                "spec_code": c.spec_code,
                "npmi": c.npmi,
                "count": c.count,
                "wavenumber_start": c.wn_start,
                "wavenumber_end": c.wn_end,
                "matched_samples": int(len(c_matches)),
                "template_count": int(patch_cnt[c.case_id]),
                "top_global_idx": top_global,
                "top_smiles": top_smiles,
                "top_score": top_score,
            }
        )

        if top is None:
            continue

        global_idx = int(top["global_idx"])
        test_pos = test_indices.index(global_idx)
        sample = dataset[global_idx]
        attn_m = compute_attention_for_case(
            model=model,
            sample=sample,
            graph_code=c.graph_code,
            num_patches=num_patches,
            num_modalities=num_modalities,
        )

        entry = {
            "raw_ir": df.iloc[global_idx][args.spectra_col],
            "smiles": str(df.iloc[global_idx][args.smiles_col]),
            "global_idx": global_idx,
            "test_pos": test_pos,
        }

        out_png = out_dir / f"{c.case_id}_idx{global_idx}.png"
        plot_case(
            out_png=out_png,
            case_def=c,
            sample_entry=entry,
            sample=sample,
            patch_template=patch_mean[c.case_id],
            attention_m=attn_m,
            patch_len=patch_len,
            wn_min=args.wn_min,
            wn_step=args.wn_step,
        )

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df.sort_values(["npmi", "matched_samples"], ascending=[False, False]).reset_index(drop=True)
    summary_df.to_csv(out_dir / "case_study_summary.csv", index=False)

    with open(out_dir / "case_study_defs.json", "w", encoding="utf-8") as f:
        json.dump([c.__dict__ for c in case_defs], f, indent=2)

    print("=== Case study mining done ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
