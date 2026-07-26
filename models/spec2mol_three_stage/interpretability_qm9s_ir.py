from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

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


PRIOR_IR_RANGES: dict[str, tuple[float, float]] = {
    "alcohol_oh": (3200.0, 3550.0),
    "phenol_oh": (3200.0, 3550.0),
    "carboxylic_acid": (2500.0, 3300.0),
    "aldehyde": (1720.0, 1740.0),
    "ketone": (1680.0, 1750.0),
    "ester": (1735.0, 1755.0),
    "ether": (1000.0, 1300.0),
    "amide": (1630.0, 1690.0),
    "amine_primary": (3300.0, 3500.0),
    "amine_secondary": (3300.0, 3500.0),
    "amine_tertiary": (1020.0, 1250.0),
    "nitrile": (2200.0, 2260.0),
    "alkene": (1620.0, 1680.0),
    "alkyne": (2100.0, 2260.0),
    "aromatic_ring": (1450.0, 1600.0),
    "halide": (500.0, 850.0),
    "thioether": (650.0, 750.0),
    "sulfone": (1120.0, 1350.0),
    "imine": (1640.0, 1690.0),
}


@dataclass
class Accumulators:
    cnt_g: np.ndarray
    cnt_ms: np.ndarray
    cnt_gms: np.ndarray
    phi_sum: np.ndarray
    phi_cnt: np.ndarray
    graph_fg_cnt: np.ndarray
    graph_freq: np.ndarray
    patch_sum: np.ndarray
    patch_sq_sum: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QM9S-IR interpretability analysis for Stage3 (A/B/C/E)")
    parser.add_argument("--stage2_ckpt", type=str, required=True)
    parser.add_argument("--stage3_ckpt", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--mol_token_cache_path", type=str, required=True)
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--spectra_col", type=str, default="ir")
    parser.add_argument("--spectra_modalities", type=str, default="ir")
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_eval", type=int, default=None)
    parser.add_argument("--min_count", type=int, default=30)
    parser.add_argument("--topk_local", type=int, default=5)
    parser.add_argument("--fg_prob_threshold", type=float, default=0.7)
    parser.add_argument("--min_graph_code_freq", type=int, default=20)
    parser.add_argument("--dict_fg_prob_threshold", type=float, default=0.45)
    parser.add_argument("--dict_graph_topk_fallback", type=int, default=12)
    parser.add_argument("--dict_fallback_min_fg_prob", type=float, default=0.12)
    parser.add_argument("--dict_fallback_prob_ratio", type=float, default=0.6)
    parser.add_argument("--dict_peak_min_height", type=float, default=1.0)
    parser.add_argument("--dict_peak_min_freq", type=int, default=20)
    parser.add_argument("--dict_q_max", type=float, default=0.2)
    parser.add_argument("--dict_min_relations_per_fg", type=int, default=5)
    parser.add_argument("--dict_peak_weight", type=float, default=0.35)
    parser.add_argument("--dict_quantile_low", type=float, default=0.10)
    parser.add_argument("--dict_quantile_high", type=float, default=0.90)
    parser.add_argument("--wn_min", type=float, default=500.0)
    parser.add_argument("--wn_step", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, required=True)
    return parser.parse_args()


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)

    sorted_x = x[order]
    start = 0
    n = len(x)
    while start < n:
        end = start + 1
        while end < n and sorted_x[end] == sorted_x[start]:
            end += 1
        if end - start > 1:
            avg = 0.5 * (start + 1 + end)
            ranks[order[start:end]] = avg
        start = end
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    x0 = rx - rx.mean()
    y0 = ry - ry.mean()
    den = np.sqrt((x0 * x0).sum() * (y0 * y0).sum())
    if den <= 0:
        return float("nan")
    return float((x0 * y0).sum() / den)


def _fdr_bh(p_values: np.ndarray) -> np.ndarray:
    m = p_values.size
    if m == 0:
        return p_values.copy()
    order = np.argsort(p_values)
    p_sorted = p_values[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = p_sorted * (m / ranks)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    return q


def _find_main_peak_and_fwhm(patch: np.ndarray) -> tuple[int, float, float]:
    if patch.size == 0:
        return 0, 0.0, 0.0
    if patch.size == 1:
        return 0, float(patch[0]), 0.0

    inner = (patch[1:-1] > patch[:-2]) & (patch[1:-1] >= patch[2:])
    cand = np.where(inner)[0] + 1
    if cand.size == 0:
        peak_idx = int(np.argmax(patch))
    else:
        peak_idx = int(cand[np.argmax(patch[cand])])

    peak_h = float(patch[peak_idx])
    if peak_h <= 0:
        return peak_idx, peak_h, 0.0

    half = peak_h * 0.5
    left = peak_idx
    while left > 0 and patch[left] > half:
        left -= 1
    right = peak_idx
    while right < patch.size - 1 and patch[right] > half:
        right += 1
    fwhm = float(max(0, right - left))
    return peak_idx, peak_h, fwhm


def _calc_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    if a1 <= a0 or b1 <= b0:
        return 0.0
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    if union <= 0:
        return 0.0
    return float(inter / union)


def _distance_to_range(x: float, lo: float, hi: float) -> float:
    if np.isnan(lo) or np.isnan(hi):
        return float("nan")
    if lo <= x <= hi:
        return 0.0
    return float(min(abs(x - lo), abs(x - hi)))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("nan")
    q = float(np.clip(q, 0.0, 1.0))
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 0.0)
    total = float(w.sum())
    if total <= 0:
        return float(np.quantile(v, q))
    cw = np.cumsum(w) / total
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(max(idx, 0), v.size - 1)
    return float(v[idx])


def build_fg_matrix(smiles_list: list[str], fg_names: list[str]) -> np.ndarray:
    fg_patterns = [Chem.MolFromSmarts(SMARTS_FG[n]) for n in fg_names]
    out = np.zeros((len(smiles_list), len(fg_names)), dtype=np.int32)
    for i, smi in enumerate(tqdm(smiles_list, desc="label_fg", leave=False)):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        for j, patt in enumerate(fg_patterns):
            if patt is not None and mol.HasSubstructMatch(patt):
                out[i, j] = 1
    return out


def make_dataset(
    args: argparse.Namespace,
    stage3_ckpt: dict,
    stage2_ckpt: dict,
) -> tuple[Stage2Dataset, list[int], pd.DataFrame, list[str], int, int, int, int, np.ndarray]:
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
        augment_seed=int(stage3_ckpt["meta"].get("seed", args.seed)),
        spectra_point_perturb_ratio=0.0,
    )
    dataset.set_randomized(False)

    train_ratio = float(stage3_ckpt["meta"].get("train_ratio", stage2_ckpt["args"].get("train_ratio", 0.9)))
    val_ratio = float(stage3_ckpt["meta"].get("val_ratio", stage2_ckpt["args"].get("val_ratio", 0.05)))
    seed = int(stage3_ckpt["meta"].get("seed", stage2_ckpt["args"].get("seed", args.seed)))
    _, _, test_indices = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    if args.max_eval is not None:
        test_indices = test_indices[: int(args.max_eval)]

    if len(test_indices) == 0:
        raise RuntimeError("Empty test split after filtering.")

    sample0 = dataset[test_indices[0]]
    spec_len = int(sample0["spectra"].shape[-1])
    spec_patch_len = int(stage2_ckpt["args"]["spec_patch_len"])
    num_modalities = int(stage2_ckpt["meta"].get("num_modalities", 1))
    padded_len = ((spec_len + spec_patch_len - 1) // spec_patch_len) * spec_patch_len
    num_patches = padded_len // spec_patch_len

    fg_names = list(SMARTS_FG.keys())
    fg_matrix = build_fg_matrix(df[args.smiles_col].astype(str).tolist(), fg_names)

    return dataset, test_indices, df, fg_names, spec_patch_len, num_patches, spec_len, num_modalities, fg_matrix


def init_accumulators(k_g: int, k_s: int, m: int, patch_len: int, num_fg: int) -> Accumulators:
    return Accumulators(
        cnt_g=np.zeros((k_g,), dtype=np.int32),
        cnt_ms=np.zeros((m, k_s), dtype=np.int32),
        cnt_gms=np.zeros((k_g, m, k_s), dtype=np.int32),
        phi_sum=np.zeros((k_g, m), dtype=np.float64),
        phi_cnt=np.zeros((k_g,), dtype=np.int64),
        graph_fg_cnt=np.zeros((k_g, num_fg), dtype=np.int64),
        graph_freq=np.zeros((k_g,), dtype=np.int64),
        patch_sum=np.zeros((m, k_s, patch_len), dtype=np.float64),
        patch_sq_sum=np.zeros((m, k_s, patch_len), dtype=np.float64),
    )


def run_collection(
    model,
    dataset: Stage2Dataset,
    test_indices: list[int],
    fg_matrix: np.ndarray,
    fg_names: list[str],
    spec_patch_len: int,
    num_patches: int,
    num_modalities: int,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Accumulators, int, int, int]:
    special = model.special_tokens
    k_g = int(model.translator.config.vocab_size - special.offset)
    k_s = int(model.spectra_vqvae.codebook_size)

    acc = init_accumulators(k_g=k_g, k_s=k_s, m=num_patches, patch_len=spec_patch_len, num_fg=len(fg_names))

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
        pbar = tqdm(loader, desc="collect", leave=False)
        for batch in pbar:
            spectra = batch["spectra"].to(device)
            labels = batch["labels"].to(device)
            target_ids = batch["target_ids"].cpu().numpy()

            enc_hidden, enc_mask = model.spectra_vqvae.encode(spectra)
            z_q, indices, _ = model.spectra_vqvae.quantize(enc_hidden, enc_mask)

            if indices.dim() == 3:
                spec_idx = indices[:, :, 0]
            else:
                spec_idx = indices
            spec_idx_np = spec_idx.cpu().numpy().astype(np.int32, copy=False)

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
            if out.cross_attentions is None or len(out.cross_attentions) == 0:
                raise RuntimeError(
                    "cross_attentions is empty. Please force eager attention implementation "
                    "(e.g., model.translator.set_attn_implementation('eager'))."
                )
            cross_last = out.cross_attentions[-1].mean(dim=1).cpu().numpy()

            clean = batch["clean_spectra"].cpu().numpy()
            bsz = clean.shape[0]
            l = clean.shape[-1]
            padded_len = num_patches * spec_patch_len
            if l < padded_len:
                clean_pad = np.pad(clean, ((0, 0), (0, 0), (0, padded_len - l)), mode="constant")
            else:
                clean_pad = clean[..., :padded_len]
            # [B, C, M, P]
            patches = clean_pad.reshape(bsz, num_modalities, num_patches, spec_patch_len)

            for i in range(bsz):
                global_idx = test_indices[ptr]
                ptr += 1

                toks = target_ids[i]
                valid = (toks >= special.offset) & (toks < special.offset + k_g)
                g_seq = (toks[valid] - special.offset).astype(np.int32, copy=False)
                if g_seq.size == 0:
                    continue
                gset = np.unique(g_seq)

                acc.cnt_g[gset] += 1
                acc.graph_freq[gset] += 1
                acc.graph_fg_cnt[gset] += fg_matrix[global_idx]

                spec_row = spec_idx_np[i]
                if spec_row.shape[0] != num_modalities * num_patches:
                    raise RuntimeError(
                        f"Spec token length mismatch: got {spec_row.shape[0]}, expected {num_modalities * num_patches}"
                    )
                spec_row = spec_row.reshape(num_modalities, num_patches)
                # QM9S-IR uses one modality; keep first channel for (m, s) statistics.
                spec_row_main = spec_row[0]

                for m_idx, s_id in enumerate(spec_row_main.tolist()):
                    acc.cnt_ms[m_idx, s_id] += 1
                    acc.cnt_gms[gset, m_idx, s_id] += 1

                    pvec = patches[i, 0, m_idx]
                    acc.patch_sum[m_idx, s_id] += pvec
                    acc.patch_sq_sum[m_idx, s_id] += pvec * pvec

                attn_i = cross_last[i]
                for n, g in enumerate(g_seq.tolist()):
                    if n >= attn_i.shape[0]:
                        break
                    attn_vec = attn_i[n]
                    if attn_vec.shape[0] != num_modalities * num_patches:
                        continue
                    attn_m = attn_vec.reshape(num_modalities, num_patches).mean(axis=0)
                    acc.phi_sum[g] += attn_m
                    acc.phi_cnt[g] += 1

    return acc, k_g, k_s, len(test_indices)


def build_npmi_table(
    acc: Accumulators,
    n_samples: int,
    min_count: int,
    wn_min: float,
    wn_step: float,
    patch_len: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    mask = acc.cnt_gms >= int(min_count)
    g_idx, m_idx, s_idx = np.where(mask)

    if g_idx.size == 0:
        empty = pd.DataFrame(
            columns=[
                "graph_code",
                "position_m",
                "spec_code",
                "count",
                "npmi",
                "p_value",
                "fdr_q",
                "wavenumber_start",
                "wavenumber_end",
            ]
        )
        psi = np.full((acc.cnt_g.shape[0], acc.cnt_ms.shape[0]), np.nan, dtype=np.float64)
        best_s = np.full((acc.cnt_g.shape[0], acc.cnt_ms.shape[0]), -1, dtype=np.int32)
        return empty, psi, best_s

    c = acc.cnt_gms[g_idx, m_idx, s_idx].astype(np.float64)
    p_joint = c / float(n_samples)
    p_g = acc.cnt_g[g_idx].astype(np.float64) / float(n_samples)
    p_ms = acc.cnt_ms[m_idx, s_idx].astype(np.float64) / float(n_samples)

    eps = 1e-12
    num = np.log(np.maximum(p_joint, eps) / np.maximum(p_g * p_ms, eps))
    den = -np.log(np.maximum(p_joint, eps))
    npmi = num / np.maximum(den, eps)

    a = c
    b = acc.cnt_g[g_idx].astype(np.float64) - a
    c01 = acc.cnt_ms[m_idx, s_idx].astype(np.float64) - a
    d = float(n_samples) - a - b - c01
    chi2_num = float(n_samples) * np.square(a * d - b * c01)
    chi2_den = (a + b) * (c01 + d) * (a + c01) * (b + d)
    chi2 = chi2_num / np.maximum(chi2_den, eps)
    z = np.sqrt(np.maximum(chi2, 0.0) / 2.0)
    p_values = np.fromiter((math.erfc(float(v)) for v in z), dtype=np.float64, count=z.size)
    q_values = _fdr_bh(p_values)

    w_start = wn_min + m_idx.astype(np.float64) * patch_len * wn_step
    w_end = wn_min + (m_idx.astype(np.float64) + 1.0) * patch_len * wn_step

    table = pd.DataFrame(
        {
            "graph_code": g_idx.astype(np.int32),
            "position_m": m_idx.astype(np.int32),
            "spec_code": s_idx.astype(np.int32),
            "count": c.astype(np.int32),
            "npmi": npmi.astype(np.float64),
            "p_value": p_values.astype(np.float64),
            "fdr_q": q_values.astype(np.float64),
            "wavenumber_start": w_start,
            "wavenumber_end": w_end,
        }
    )
    table = table.sort_values(["npmi", "count"], ascending=[False, False]).reset_index(drop=True)

    k_g = acc.cnt_g.shape[0]
    m = acc.cnt_ms.shape[0]
    psi = np.full((k_g, m), np.nan, dtype=np.float64)
    best_s = np.full((k_g, m), -1, dtype=np.int32)

    for row in table.itertuples(index=False):
        g = int(row.graph_code)
        mm = int(row.position_m)
        val = float(row.npmi)
        if np.isnan(psi[g, mm]) or val > psi[g, mm]:
            psi[g, mm] = val
            best_s[g, mm] = int(row.spec_code)

    return table, psi, best_s


def build_graph_profile(acc: Accumulators, fg_names: list[str]) -> pd.DataFrame:
    rows = []
    fg_totals = acc.graph_fg_cnt.sum(axis=1)
    for g in range(acc.graph_freq.shape[0]):
        freq = int(acc.graph_freq[g])
        if freq <= 0:
            continue
        probs = acc.graph_fg_cnt[g].astype(np.float64) / float(freq)
        top_idx = int(np.argmax(probs))
        rows.append(
            {
                "graph_code": g,
                "freq": freq,
                "fg_positive_total": int(fg_totals[g]),
                "top_FG": fg_names[top_idx],
                "p_top_FG": float(probs[top_idx]),
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["freq", "p_top_FG"], ascending=[False, False]).reset_index(drop=True)
    return out


def build_graph_fg_prob_table(acc: Accumulators, fg_names: list[str]) -> pd.DataFrame:
    k_g = int(acc.graph_freq.shape[0])
    freq = acc.graph_freq.astype(np.int64)
    den = np.maximum(freq.astype(np.float64), 1.0)
    probs = acc.graph_fg_cnt.astype(np.float64) / den[:, None]

    rows = {
        "graph_code": np.arange(k_g, dtype=np.int32),
        "freq": freq,
    }
    for j, fg in enumerate(fg_names):
        rows[f"p_fg__{fg}"] = probs[:, j]

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    prob_mat = probs
    top_idx = np.argmax(prob_mat, axis=1)
    top_prob = prob_mat[np.arange(prob_mat.shape[0]), top_idx]
    out["top_FG"] = [fg_names[int(i)] for i in top_idx.tolist()]
    out["p_top_FG"] = top_prob
    out = out.sort_values(["freq", "p_top_FG"], ascending=[False, False]).reset_index(drop=True)
    return out


def build_spec_profile(
    acc: Accumulators,
    wn_min: float,
    wn_step: float,
    patch_len: int,
) -> pd.DataFrame:
    m, k_s = acc.cnt_ms.shape
    rows = []
    for mm in range(m):
        for s in range(k_s):
            c = int(acc.cnt_ms[mm, s])
            if c <= 0:
                continue
            mean_patch = acc.patch_sum[mm, s] / float(c)
            var_patch = acc.patch_sq_sum[mm, s] / float(c) - mean_patch * mean_patch
            var_patch = np.maximum(var_patch, 0.0)
            std_patch = np.sqrt(var_patch)

            peak_rel, peak_h, fwhm = _find_main_peak_and_fwhm(mean_patch)
            w_start = wn_min + mm * patch_len * wn_step
            w_end = wn_min + (mm + 1) * patch_len * wn_step
            peak_abs = w_start + peak_rel * wn_step

            patch_std_mean = float(std_patch.mean())
            if peak_h < 0.15:
                shape_class = "flat_or_weak"
            elif fwhm >= patch_len / 3.0:
                shape_class = "broad_peak"
            else:
                shape_class = "sharp_peak"

            rows.append(
                {
                    "position_m": mm,
                    "wavenumber_start": w_start,
                    "wavenumber_end": w_end,
                    "spec_code": s,
                    "freq": c,
                    "mean_peak_pos": float(peak_abs),
                    "mean_peak_height": float(peak_h),
                    "mean_fwhm": float(fwhm),
                    "mean_patch_std": patch_std_mean,
                    "shape_class": shape_class,
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["freq", "mean_peak_height"], ascending=[False, False]).reset_index(drop=True)
    return out


def attention_consistency(
    acc: Accumulators,
    psi: np.ndarray,
    topk: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    phi = acc.phi_sum / np.maximum(acc.phi_cnt[:, None], 1)
    phi_df = pd.DataFrame(phi)
    phi_df.index.name = "graph_code"

    valid = (~np.isnan(psi)) & (acc.phi_cnt[:, None] > 0)
    x = phi[valid]
    y = psi[valid]
    rho = _spearman(x.astype(np.float64), y.astype(np.float64))

    jaccards = []
    k = int(max(1, topk))
    for g in range(phi.shape[0]):
        if acc.phi_cnt[g] <= 0:
            continue
        psi_row = psi[g]
        valid_m = np.where(~np.isnan(psi_row))[0]
        if valid_m.size == 0:
            continue
        phi_top = np.argsort(phi[g])[::-1][:k]
        psi_top = valid_m[np.argsort(psi_row[valid_m])[::-1][:k]]
        a = set(phi_top.tolist())
        b = set(psi_top.tolist())
        if len(a | b) == 0:
            continue
        jaccards.append(len(a & b) / float(len(a | b)))

    metrics = {
        "spearman_rho": float(rho),
        "mean_topk_jaccard": float(np.mean(jaccards)) if len(jaccards) > 0 else float("nan"),
        "num_graph_codes_with_attention": int((acc.phi_cnt > 0).sum()),
    }
    return phi_df, metrics


def build_discovered_dictionary(
    fg_names: list[str],
    graph_fg_prob_table: pd.DataFrame,
    npmi_table: pd.DataFrame,
    spec_profile: pd.DataFrame,
    fg_prob_threshold: float,
    min_graph_code_freq: int,
    graph_topk_fallback: int,
    fallback_min_fg_prob: float,
    fallback_prob_ratio: float,
    peak_min_height: float,
    peak_min_freq: int,
    q_max: float,
    min_relations_per_fg: int,
    peak_weight: float,
    quantile_low: float,
    quantile_high: float,
    patch_len: int,
    wn_min: float,
    wn_step: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    if graph_fg_prob_table.empty or npmi_table.empty or spec_profile.empty:
        empty = pd.DataFrame(
            columns=[
                "FG",
                "candidate_graph_codes",
                "used_relations",
                "used_peak_relations",
                "prior_low",
                "prior_high",
                "disc_low_relaxed",
                "disc_high_relaxed",
                "disc_low",
                "disc_high",
                "disc_top1_center",
                "iou_relaxed",
                "iou_strict",
                "hit_at_1",
                "hit_at_3",
                "top1_distance",
                "selected_graph_codes",
            ]
        )
        return empty, {
            "mean_overlap_iou_relaxed": float("nan"),
            "mean_overlap_iou_strict": float("nan"),
            "hit_at_1_count": 0.0,
            "hit_at_3_count": 0.0,
            "num_fg": float(len(fg_names)),
            "fg_with_relation": 0.0,
        }

    gp = graph_fg_prob_table.copy()
    sp = spec_profile[["position_m", "spec_code", "freq", "mean_peak_height", "shape_class"]].rename(
        columns={"freq": "spec_freq"}
    )
    npmi_enriched = npmi_table.merge(sp, on=["position_m", "spec_code"], how="left")

    rows = []
    hit1_sum = 0
    hit3_sum = 0
    iou_relaxed_vals = []
    iou_strict_vals = []
    fg_with_relation = 0

    q_low = float(np.clip(quantile_low, 0.0, 1.0))
    q_high = float(np.clip(quantile_high, 0.0, 1.0))
    if q_high <= q_low:
        q_low, q_high = 0.10, 0.90

    for fg in fg_names:
        prior_low, prior_high = PRIOR_IR_RANGES.get(fg, (float("nan"), float("nan")))

        prob_col = f"p_fg__{fg}"
        if prob_col not in gp.columns:
            continue

        cand = gp[(gp["freq"] >= min_graph_code_freq) & (gp[prob_col] >= fg_prob_threshold)].copy()
        cand = cand.sort_values([prob_col, "freq"], ascending=[False, False])

        if cand.empty:
            fallback_pool = gp[gp["freq"] >= min_graph_code_freq].copy()
            fallback_pool = fallback_pool.sort_values([prob_col, "freq"], ascending=[False, False])
            if fallback_pool.empty:
                cand = fallback_pool
            else:
                top_prob = float(fallback_pool.iloc[0][prob_col])
                gate = max(float(fallback_min_fg_prob), top_prob * float(max(0.0, fallback_prob_ratio)))
                if top_prob < float(fallback_min_fg_prob):
                    cand = fallback_pool.iloc[:0].copy()
                else:
                    cand = fallback_pool[fallback_pool[prob_col] >= gate].head(int(max(1, graph_topk_fallback)))

        cand_codes = cand["graph_code"].astype(int).tolist()
        cand_codes_set = set(cand_codes)
        gp_prob_map = dict(zip(cand["graph_code"].astype(int).tolist(), cand[prob_col].astype(float).tolist()))

        if len(cand_codes) == 0:
            rows.append(
                {
                    "FG": fg,
                    "candidate_graph_codes": 0,
                    "used_relations": 0,
                    "used_peak_relations": 0,
                    "prior_low": prior_low,
                    "prior_high": prior_high,
                    "disc_low_relaxed": np.nan,
                    "disc_high_relaxed": np.nan,
                    "disc_low": np.nan,
                    "disc_high": np.nan,
                    "disc_top1_center": np.nan,
                    "iou_relaxed": 0.0,
                    "iou_strict": 0.0,
                    "hit_at_1": 0,
                    "hit_at_3": 0,
                    "top1_distance": np.nan,
                    "selected_graph_codes": "",
                }
            )
            iou_relaxed_vals.append(0.0)
            iou_strict_vals.append(0.0)
            continue

        tmp = npmi_enriched[npmi_enriched["graph_code"].isin(cand_codes_set)].copy()
        if q_max > 0:
            tmp = tmp[tmp["fdr_q"] <= float(q_max)]

        if tmp.empty:
            tmp = npmi_enriched[npmi_enriched["graph_code"].isin(cand_codes_set)].copy()

        if tmp.empty:
            rows.append(
                {
                    "FG": fg,
                    "candidate_graph_codes": len(cand_codes),
                    "used_relations": 0,
                    "used_peak_relations": 0,
                    "prior_low": prior_low,
                    "prior_high": prior_high,
                    "disc_low_relaxed": np.nan,
                    "disc_high_relaxed": np.nan,
                    "disc_low": np.nan,
                    "disc_high": np.nan,
                    "disc_top1_center": np.nan,
                    "iou_relaxed": 0.0,
                    "iou_strict": 0.0,
                    "hit_at_1": 0,
                    "hit_at_3": 0,
                    "top1_distance": np.nan,
                    "selected_graph_codes": ";".join(map(str, cand_codes[:8])),
                }
            )
            iou_relaxed_vals.append(0.0)
            iou_strict_vals.append(0.0)
            continue

        tmp["fg_prob"] = tmp["graph_code"].map(gp_prob_map).fillna(0.0)
        tmp["mean_peak_height"] = tmp["mean_peak_height"].fillna(0.0)
        tmp["spec_freq"] = tmp["spec_freq"].fillna(0.0)
        tmp["is_peak"] = (tmp["mean_peak_height"] >= float(peak_min_height)) & (
            tmp["spec_freq"] >= float(peak_min_freq)
        )

        peak_rows = tmp[tmp["is_peak"]].copy()
        need = int(max(1, min_relations_per_fg))
        if len(peak_rows) >= need:
            used = peak_rows.sort_values(["npmi", "count"], ascending=[False, False]).head(need)
        else:
            # If peak evidence is scarce, only use non-peak补充 when FG-token evidence is still strong.
            max_fg_prob = float(tmp["fg_prob"].max()) if len(tmp) > 0 else 0.0
            if max_fg_prob >= max(float(fallback_min_fg_prob), float(fg_prob_threshold) * 0.8):
                extra = tmp[~tmp["is_peak"]].sort_values(["npmi", "count"], ascending=[False, False]).head(
                    max(0, need - len(peak_rows))
                )
                used = pd.concat([peak_rows, extra], axis=0)
            else:
                used = peak_rows.copy()

        if used.empty:
            used = tmp.sort_values(["npmi", "count"], ascending=[False, False]).head(need)

        if used.empty:
            rows.append(
                {
                    "FG": fg,
                    "candidate_graph_codes": len(cand_codes),
                    "used_relations": 0,
                    "used_peak_relations": 0,
                    "prior_low": prior_low,
                    "prior_high": prior_high,
                    "disc_low_relaxed": np.nan,
                    "disc_high_relaxed": np.nan,
                    "disc_low": np.nan,
                    "disc_high": np.nan,
                    "disc_top1_center": np.nan,
                    "iou_relaxed": 0.0,
                    "iou_strict": 0.0,
                    "hit_at_1": 0,
                    "hit_at_3": 0,
                    "top1_distance": np.nan,
                    "selected_graph_codes": ";".join(map(str, cand_codes[:8])),
                }
            )
            iou_relaxed_vals.append(0.0)
            iou_strict_vals.append(0.0)
            continue

        centers = (used["wavenumber_start"].to_numpy(dtype=np.float64) + used["wavenumber_end"].to_numpy(dtype=np.float64)) * 0.5
        w_npmi = np.maximum(used["npmi"].to_numpy(dtype=np.float64), 0.0) + 1e-6
        w_fg = np.maximum(used["fg_prob"].to_numpy(dtype=np.float64), 1e-6)
        w_peak = 1.0 + float(max(0.0, peak_weight)) * np.maximum(used["mean_peak_height"].to_numpy(dtype=np.float64), 0.0)
        weights = w_npmi * w_fg * w_peak

        disc_low_relaxed = _weighted_quantile(centers, weights, q_low)
        disc_high_relaxed = _weighted_quantile(centers, weights, q_high)
        disc_low_strict = _weighted_quantile(centers, weights, 0.25)
        disc_high_strict = _weighted_quantile(centers, weights, 0.75)

        top_order = np.argsort(weights)[::-1]
        top_centers = centers[top_order]
        top1_center = float(top_centers[0])
        top3_centers = top_centers[:3]

        iou_relaxed = _calc_iou(disc_low_relaxed, disc_high_relaxed, prior_low, prior_high)
        iou_strict = _calc_iou(disc_low_strict, disc_high_strict, prior_low, prior_high)
        hit1 = int(prior_low <= top1_center <= prior_high)
        hit3 = int(np.any((top3_centers >= prior_low) & (top3_centers <= prior_high)))
        top1_dist = _distance_to_range(top1_center, prior_low, prior_high)

        hit1_sum += hit1
        hit3_sum += hit3
        iou_relaxed_vals.append(iou_relaxed)
        iou_strict_vals.append(iou_strict)
        fg_with_relation += 1

        rows.append(
            {
                "FG": fg,
                "candidate_graph_codes": len(cand_codes),
                "used_relations": int(len(used)),
                "used_peak_relations": int(used["is_peak"].sum()),
                "prior_low": prior_low,
                "prior_high": prior_high,
                "disc_low_relaxed": disc_low_relaxed,
                "disc_high_relaxed": disc_high_relaxed,
                "disc_low": disc_low_strict,
                "disc_high": disc_high_strict,
                "disc_top1_center": top1_center,
                "iou_relaxed": iou_relaxed,
                "iou_strict": iou_strict,
                "hit_at_1": hit1,
                "hit_at_3": hit3,
                "top1_distance": top1_dist,
                "selected_graph_codes": ";".join(map(str, cand_codes[:8])),
            }
        )

    out = pd.DataFrame(rows)
    summary = {
        "mean_overlap_iou_relaxed": float(np.mean(iou_relaxed_vals)) if len(iou_relaxed_vals) > 0 else float("nan"),
        "mean_overlap_iou_strict": float(np.mean(iou_strict_vals)) if len(iou_strict_vals) > 0 else float("nan"),
        "hit_at_1_count": float(hit1_sum),
        "hit_at_3_count": float(hit3_sum),
        "fg_with_relation": float(fg_with_relation),
        "num_fg": float(len(fg_names)),
    }
    return out, summary


def maybe_plot(
    out_dir: Path,
    graph_profile: pd.DataFrame,
    psi: np.ndarray,
    phi_df: pd.DataFrame,
) -> None:
    if plt is None:
        return

    # Global heatmap on top frequent graph codes.
    top_codes = graph_profile.head(128)["graph_code"].astype(int).tolist() if not graph_profile.empty else []
    if len(top_codes) > 0:
        hm = psi[top_codes]
        hm = np.nan_to_num(hm, nan=0.0)
        plt.figure(figsize=(14, 8))
        plt.imshow(hm, aspect="auto", cmap="viridis")
        plt.colorbar(label="max_s NPMI")
        plt.xlabel("Patch position m")
        plt.ylabel("Graph code (top-128 by frequency)")
        plt.title("QM9S-IR: Graph code vs patch-position NPMI heatmap")
        plt.tight_layout()
        plt.savefig(out_dir / "global_npmi_heatmap_top128.png", dpi=180)
        plt.close()

    # Attention vs NPMI scatter.
    phi = phi_df.to_numpy(dtype=np.float64)
    valid = ~np.isnan(psi)
    x = phi[valid]
    y = psi[valid]
    if x.size > 0 and y.size > 0:
        if x.size > 120000:
            rng = np.random.default_rng(42)
            sel = rng.choice(x.size, size=120000, replace=False)
            x = x[sel]
            y = y[sel]

        plt.figure(figsize=(6.5, 5.5))
        plt.scatter(x, y, s=3, alpha=0.15)
        plt.xlabel("Attention attribution Phi(g,m)")
        plt.ylabel("max_s NPMI(g,m,s)")
        plt.title("Attention vs NPMI")
        plt.tight_layout()
        plt.savefig(out_dir / "attention_vs_npmi_scatter.png", dpi=180)
        plt.close()


def save_table_with_fallback(df: pd.DataFrame, parquet_path: Path, csv_path: Path) -> str:
    try:
        df.to_parquet(parquet_path, index=False)
        return str(parquet_path)
    except Exception:
        df.to_csv(csv_path, index=False)
        return str(csv_path)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, stage3_ckpt, stage2_ckpt, _ = load_stage3_model(args.stage3_ckpt, args.stage2_ckpt, device)

    # SDPA kernels in some transformers versions do not emit attention maps.
    try:
        model.translator.set_attn_implementation("eager")
    except Exception:
        model.translator.config._attn_implementation = "eager"

    dataset, test_indices, df, fg_names, patch_len, num_patches, spec_len, num_modalities, fg_matrix = make_dataset(
        args=args,
        stage3_ckpt=stage3_ckpt,
        stage2_ckpt=stage2_ckpt,
    )

    acc, k_g, k_s, n_samples = run_collection(
        model=model,
        dataset=dataset,
        test_indices=test_indices,
        fg_matrix=fg_matrix,
        fg_names=fg_names,
        spec_patch_len=patch_len,
        num_patches=num_patches,
        num_modalities=num_modalities,
        args=args,
        device=device,
    )

    npmi_table, psi, best_s = build_npmi_table(
        acc=acc,
        n_samples=n_samples,
        min_count=args.min_count,
        wn_min=args.wn_min,
        wn_step=args.wn_step,
        patch_len=patch_len,
    )
    graph_profile = build_graph_profile(acc=acc, fg_names=fg_names)
    graph_fg_prob_table = build_graph_fg_prob_table(acc=acc, fg_names=fg_names)
    spec_profile = build_spec_profile(
        acc=acc,
        wn_min=args.wn_min,
        wn_step=args.wn_step,
        patch_len=patch_len,
    )
    phi_df, consistency = attention_consistency(acc=acc, psi=psi, topk=args.topk_local)

    discovered_dict, dict_summary = build_discovered_dictionary(
        fg_names=fg_names,
        graph_fg_prob_table=graph_fg_prob_table,
        npmi_table=npmi_table,
        spec_profile=spec_profile,
        fg_prob_threshold=args.dict_fg_prob_threshold,
        min_graph_code_freq=args.min_graph_code_freq,
        graph_topk_fallback=args.dict_graph_topk_fallback,
        fallback_min_fg_prob=args.dict_fallback_min_fg_prob,
        fallback_prob_ratio=args.dict_fallback_prob_ratio,
        peak_min_height=args.dict_peak_min_height,
        peak_min_freq=args.dict_peak_min_freq,
        q_max=args.dict_q_max,
        min_relations_per_fg=args.dict_min_relations_per_fg,
        peak_weight=args.dict_peak_weight,
        quantile_low=args.dict_quantile_low,
        quantile_high=args.dict_quantile_high,
        patch_len=patch_len,
        wn_min=args.wn_min,
        wn_step=args.wn_step,
    )

    np.save(out_dir / "psi_max_npmi.npy", psi)
    np.save(out_dir / "best_s_for_psi.npy", best_s)
    np.save(out_dir / "phi_sum.npy", acc.phi_sum)
    np.save(out_dir / "phi_cnt.npy", acc.phi_cnt)

    graph_profile.to_csv(out_dir / "graph_code_profile.csv", index=False)
    graph_fg_prob_table.to_csv(out_dir / "graph_fg_prob_table.csv", index=False)
    spec_profile.to_csv(out_dir / "spec_code_profile.csv", index=False)
    phi_df.to_csv(out_dir / "attention_phi.csv")
    discovered_dict.to_csv(out_dir / "discovered_dictionary.csv", index=False)
    npmi_saved = save_table_with_fallback(
        npmi_table,
        parquet_path=out_dir / "npmi_table.parquet",
        csv_path=out_dir / "npmi_table.csv",
    )

    maybe_plot(out_dir=out_dir, graph_profile=graph_profile, psi=psi, phi_df=phi_df)

    summary = {
        "n_samples": int(n_samples),
        "device": str(device),
        "k_graph": int(k_g),
        "k_spec": int(k_s),
        "spec_len": int(spec_len),
        "num_patches": int(num_patches),
        "patch_len": int(patch_len),
        "num_modalities": int(num_modalities),
        "npmi_rows": int(len(npmi_table)),
        "npmi_saved_path": npmi_saved,
        "attention_consistency": consistency,
        "dictionary_summary": dict_summary,
        "assumptions": {
            "wavenumber_min": float(args.wn_min),
            "wavenumber_step": float(args.wn_step),
            "note": "QM9S-IR axis metadata is not stored in checkpoints; this script uses user-provided wn_min/wn_step.",
        },
        "dictionary_v2_settings": {
            "dict_fg_prob_threshold": float(args.dict_fg_prob_threshold),
            "dict_graph_topk_fallback": int(args.dict_graph_topk_fallback),
            "dict_fallback_min_fg_prob": float(args.dict_fallback_min_fg_prob),
            "dict_fallback_prob_ratio": float(args.dict_fallback_prob_ratio),
            "dict_peak_min_height": float(args.dict_peak_min_height),
            "dict_peak_min_freq": int(args.dict_peak_min_freq),
            "dict_q_max": float(args.dict_q_max),
            "dict_min_relations_per_fg": int(args.dict_min_relations_per_fg),
            "dict_peak_weight": float(args.dict_peak_weight),
            "dict_quantile_low": float(args.dict_quantile_low),
            "dict_quantile_high": float(args.dict_quantile_high),
        },
    }

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Interpretability Analysis Completed ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
