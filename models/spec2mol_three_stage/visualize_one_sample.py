from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.spec2mol_three_stage.dataset import Stage2Dataset
from models.spec2mol_three_stage.stage3_evaluate import (
    align_generated_to_target,
    build_multispectra_list,
    canonicalize_smiles,
    decode_codes_to_smiles,
    load_mol_model,
    load_stage2_model,
    load_stage3_model,
    resolve_spectra_modalities,
    tokens_to_code_ids,
)
from models.spec2mol_three_stage.split_utils import deterministic_train_val_test_indices


def parse_topk_values(value: str) -> list[int]:
    raw = [x.strip() for x in str(value).split(",") if x.strip()]
    out: list[int] = []
    seen: set[int] = set()
    for one in raw:
        k = int(one)
        if k <= 0:
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append(k)

    if len(out) == 0:
        raise ValueError("No valid top-k values were parsed.")

    return sorted(out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize one stage3 prediction sample (spectra -> canonical SMILES)")

    parser.add_argument("--stage2_ckpt", type=str, default="./models/spec2mol_three_stage/checkpoints_stage2/best.pt")
    parser.add_argument(
        "--stage3_ckpt",
        type=str,
        default="",
        help="Stage3 translator ckpt path. If empty, fallback to legacy stage2 monolithic ckpt.",
    )
    parser.add_argument("--mol_ckpt", type=str, default="./models/mol_vqvae/checkpoints/best.pt")
    parser.add_argument("--data_path", type=str, default="./data/qm9s_data_df_all_spectra_smiles.pkl")
    parser.add_argument("--spectra_col", type=str, default="ir")
    parser.add_argument(
        "--spectra_modalities",
        type=str,
        default="",
        help="Comma-separated modalities to use, e.g. ir or ir,uv,raman. Empty means infer from stage2 ckpt.",
    )
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--mol_token_cache_path", type=str, default="./data/cache/stage2_mol_token_new.pt")

    parser.add_argument("--val_index", type=int, default=0, help="Index within validation split")
    parser.add_argument("--num_beams", type=int, default=5)
    parser.add_argument(
        "--num_return_sequences",
        type=int,
        default=30,
        help="Number of generated candidates for one sample. Should be larger than max(top-k).",
    )
    parser.add_argument(
        "--topk_values",
        type=str,
        default="1,3,5,10",
        help="Comma-separated top-k values to report after filtering, e.g. 1,3,5,10",
    )

    parser.add_argument(
        "--out_png",
        type=str,
        default="./models/spec2mol_three_stage/visualizations/sample_val_0000.png",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topk_values = parse_topk_values(args.topk_values)

    use_new_stage3 = bool(str(args.stage3_ckpt).strip())
    if use_new_stage3:
        model, stage3_ckpt, stage2_ckpt, special = load_stage3_model(args.stage3_ckpt, args.stage2_ckpt, device)
        source_ckpt = stage3_ckpt
        train_ratio = float(stage3_ckpt["meta"].get("train_ratio", stage2_ckpt["args"].get("train_ratio", 0.85)))
        val_ratio = float(stage3_ckpt["meta"].get("val_ratio", stage2_ckpt["args"].get("val_ratio", 0.05)))
        seed = int(stage3_ckpt["meta"].get("seed", stage2_ckpt["args"].get("seed", 42)))
        token_cache_path = stage3_ckpt["args"].get("mol_token_cache_path", args.mol_token_cache_path)
        data_path = stage3_ckpt["args"].get("data_path", "")
        if not str(data_path).strip():
            data_path = stage2_ckpt["args"].get("data_path", args.data_path)
    else:
        model, source_ckpt, special = load_stage2_model(args.stage2_ckpt, device)
        train_ratio = float(source_ckpt["args"].get("train_ratio", 0.85))
        val_ratio = float(source_ckpt["args"].get("val_ratio", 0.05))
        seed = int(source_ckpt["args"].get("seed", 42))
        token_cache_path = source_ckpt["args"].get("mol_token_cache_path", args.mol_token_cache_path)
        data_path = source_ckpt["args"].get("data_path", args.data_path)

    mol_model = load_mol_model(args.mol_ckpt, device)

    payload = torch.load(token_cache_path, map_location="cpu")
    mol_token_variants = payload.get("mol_token_variants", None)
    if mol_token_variants is None:
        legacy_tokens = payload["mol_tokens"]
        mol_token_variants = [[t] for t in legacy_tokens]

    df = pd.read_pickle(data_path)
    if source_ckpt["args"].get("max_pairs", None) is not None:
        df = df.iloc[: int(source_ckpt["args"]["max_pairs"])].reset_index(drop=True)

    selected_modalities = resolve_spectra_modalities(args, source_ckpt, df)
    spectra_list = build_multispectra_list(df, selected_modalities)

    mean = np.asarray(source_ckpt["meta"]["spec_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(source_ckpt["meta"]["spec_std"], dtype=np.float32).reshape(-1)
    spectra_preprocess = str(source_ckpt["meta"].get("spectra_preprocess", "global_zscore"))

    dataset = Stage2Dataset(
        spectra_list=spectra_list,
        mol_token_variants=mol_token_variants,
        mean=mean,
        std=std,
        spectra_preprocess=spectra_preprocess,
        augment_seed=seed,
    )

    _, val_indices, _ = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    if len(val_indices) == 0:
        raise RuntimeError("Validation split is empty.")
    if not (0 <= args.val_index < len(val_indices)):
        raise ValueError(f"val_index {args.val_index} out of range [0, {len(val_indices) - 1}].")

    global_idx = val_indices[args.val_index]
    sample = dataset[global_idx]

    spectra_norm = sample["spectra"].unsqueeze(0).to(device)
    target_len = sample["mol_tokens"].shape[0]
    max_topk = max(topk_values)
    num_return_sequences = max(int(args.num_return_sequences), max_topk + 5)
    num_beams = max(int(args.num_beams), num_return_sequences)

    with torch.no_grad():
        try:
            generated = model.generate(
                spectra=spectra_norm,
                max_length=target_len + 1,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
            )
        except TypeError:
            generated = model.generate(
                spectra=spectra_norm,
                max_length=target_len + 1,
                num_beams=num_beams,
            )

    generated = align_generated_to_target(
        generated,
        target_len=target_len,
        decoder_start_id=model.translator.config.decoder_start_token_id,
        pad_id=special.pad_id,
    )

    raw_rows = generated.cpu().tolist()
    raw_pred_smiles: list[str | None] = []
    for row in raw_rows:
        code_ids = tokens_to_code_ids(
            row,
            special,
            codebook_size=int(mol_model.vq.codebook_size),
            max_nodes=mol_model.max_num_nodes,
        )
        pred_smiles = decode_codes_to_smiles(mol_model, code_ids, device)
        raw_pred_smiles.append(pred_smiles)

    unique_valid_preds: list[str] = []
    seen_preds: set[str] = set()
    for pred in raw_pred_smiles:
        if pred is None or pred in seen_preds:
            continue
        seen_preds.add(pred)
        unique_valid_preds.append(pred)

    target_smiles_raw = str(df.iloc[global_idx][args.smiles_col])
    target_smiles = canonicalize_smiles(target_smiles_raw)

    top1_pred = unique_valid_preds[0] if len(unique_valid_preds) > 0 else None
    is_match = top1_pred is not None and target_smiles is not None and top1_pred == target_smiles

    os.makedirs(os.path.dirname(args.out_png), exist_ok=True)

    if len(selected_modalities) == 1:
        spectra_raw = np.asarray(df.iloc[global_idx][selected_modalities[0]], dtype=np.float32).reshape(-1)
        x = np.arange(spectra_raw.shape[0])

        plt.figure(figsize=(12, 4))
        plt.plot(x, spectra_raw, linewidth=1.2, color="#1f77b4")
        plt.title(
            f"Stage3 Sample (val_idx={args.val_index}, global_idx={global_idx}, modality={selected_modalities[0]}, match={is_match})"
        )
        plt.xlabel("Index")
        plt.ylabel("Intensity")
        plt.tight_layout()
        plt.savefig(args.out_png, dpi=150)
        plt.close()
    else:
        fig, axes = plt.subplots(len(selected_modalities), 1, figsize=(12, 3.2 * len(selected_modalities)), sharex=True)
        if not isinstance(axes, np.ndarray):
            axes = np.asarray([axes])

        for ax, modality in zip(axes, selected_modalities):
            spectra_raw = np.asarray(df.iloc[global_idx][modality], dtype=np.float32).reshape(-1)
            x = np.arange(spectra_raw.shape[0])
            ax.plot(x, spectra_raw, linewidth=1.1)
            ax.set_ylabel(f"{modality}")

        axes[0].set_title(f"Stage3 Sample (val_idx={args.val_index}, global_idx={global_idx}, match={is_match})")
        axes[-1].set_xlabel("Index")
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=150)
        plt.close(fig)

    print("=== Stage3 One-Sample Visualization ===")
    print(f"val_index: {args.val_index}")
    print(f"global_index: {global_idx}")
    print(f"target_smiles_raw: {target_smiles_raw}")
    print(f"target_smiles_canonical: {target_smiles}")
    print(f"generation_num_beams: {num_beams}")
    print(f"generation_num_return_sequences: {num_return_sequences}")
    print(f"raw_candidates_total: {len(raw_pred_smiles)}")
    for i, pred in enumerate(raw_pred_smiles, start=1):
        print(f"raw_pred_{i:02d}: {pred}")

    print(f"unique_valid_candidates_total: {len(unique_valid_preds)}")
    for i, pred in enumerate(unique_valid_preds, start=1):
        print(f"filtered_pred_{i:02d}: {pred}")

    print(f"pred_smiles_top1: {top1_pred}")
    print(f"exact_match: {is_match}")
    for k in topk_values:
        topk_preds = unique_valid_preds[:k]
        topk_hit = target_smiles is not None and target_smiles in topk_preds
        print(f"top{k}_preds: {topk_preds}")
        print(f"top{k}_hit: {topk_hit}")

    print(f"saved_plot: {args.out_png}")


if __name__ == "__main__":
    main()
