from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.spec2mol_three_stage.dataset import (
    SUPPORTED_SPECTRA_PREPROCESS,
    Stage2SpectraDataset,
    stage2_spectra_collate_fn,
)
from models.spec2mol_three_stage.model import SpectraDecoder, SpectraEncoder, SpectraVQVAE
from models.spec2mol_three_stage.split_utils import deterministic_train_val_test_indices

SUPPORTED_SPECTRA_MODALITIES = ("ir", "uv", "raman")

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None


class InverseSquareRootScheduler:
    def __init__(self, optimizer: Optimizer, warmup_steps: int, lr: float):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.lr = lr
        self.warmup_factor = lr / warmup_steps if warmup_steps > 0 else 0
        self.decay_factor = lr * (warmup_steps**0.5) if warmup_steps > 0 else lr

    def step(self, step: int):
        if step < self.warmup_steps:
            new_lr = step * self.warmup_factor
        else:
            new_lr = self.decay_factor * (step**-0.5)

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = new_lr
        return new_lr


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage2: train spectra-only VQVAE")

    parser.add_argument("--data_path", type=str, default="./data/qm9s_data_df_all_spectra_smiles.pkl")
    parser.add_argument("--spectra_col", type=str, default="ir")
    parser.add_argument(
        "--spectra_modalities",
        type=str,
        default="",
        help="Comma-separated modalities to use, e.g. ir or ir,uv,raman. Empty means use --spectra_col.",
    )
    parser.add_argument("--max_pairs", type=int, default=None)

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=520)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--spectra_point_perturb_ratio", type=float, default=0) # 0.15
    parser.add_argument(
        "--spectra_preprocess",
        type=str,
        default="log1p_only",
        choices=list(SUPPORTED_SPECTRA_PREPROCESS),
        help="Spectra preprocessing mode applied before normalization.",
    )
    parser.add_argument("--recon_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--recon_loss_type",
        type=str,
        default="sobolev",
        choices=["mse", "cosine", "mse_cosine", "sobolev"],
        help="Reconstruction loss type.",
    )
    parser.add_argument(
        "--recon_mse_weight",
        type=float,
        default=0.3,
        help="Weight for MSE term when recon_loss_type=mse_cosine.",
    )
    parser.add_argument(
        "--recon_cosine_weight",
        type=float,
        default=0.7,
        help="Weight for cosine term when recon_loss_type=mse_cosine.",
    )
    parser.add_argument(
        "--sobolev_alpha",
        type=float,
        default=1.0,
        help="Alpha for MSE term in Sobolev loss.",
    )
    parser.add_argument(
        "--sobolev_beta",
        type=float,
        default=1.0,
        help="Beta for second-derivative MSE term in Sobolev loss.",
    )
    parser.add_argument(
        "--sobolev_derivative_order",
        type=int,
        default=1,
        choices=[1, 2],
        help="Derivative order used in Sobolev loss: 1 for first derivative, 2 for second derivative.",
    )
    parser.add_argument("--vq_codebook_size", type=int, default=1024)
    parser.add_argument(
        "--vq_codebook_dim",
        type=int,
        default=32,
        help="Codebook embedding dim. If different from spec_d_model, use linear projection before/after quantization.",
    )
    parser.add_argument("--vq_commitment_weight", type=float, default=1.0)
    parser.add_argument("--vq_decay", type=float, default=0.99)
    parser.add_argument("--vq_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--vq_num_quantizers",
        type=int,
        default=1,
        help="Number of residual quantization layers. 1 means standard single-layer VQ.",
    )

    parser.add_argument("--spec_patch_len", type=int, default=32)
    parser.add_argument("--spec_d_model", type=int, default=256)
    parser.add_argument("--spec_heads", type=int, default=8)
    parser.add_argument("--spec_layers", type=int, default=6)
    parser.add_argument("--spec_decoder_layers", type=int, default=3)
    parser.add_argument("--spec_ffn_dim", type=int, default=1024)
    parser.add_argument("--spec_dropout", type=float, default=0.1)

    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_dir", type=str, default="./models/spec2mol_three_stage/checkpoints_stage2")
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)

    parser.add_argument("--swanlab_project", type=str, default="VQFinal_Stage2")
    parser.add_argument("--swanlab_experiment", type=str, default="spec-vqvae")

    return parser.parse_args()


def _parse_selected_modalities(args: argparse.Namespace) -> list[str]:
    if str(args.spectra_modalities).strip():
        raw = [x.strip().lower() for x in str(args.spectra_modalities).split(",") if x.strip()]
    else:
        raw = [str(args.spectra_col).strip().lower()]

    seen = set()
    selected: list[str] = []
    for m in raw:
        if m and m not in seen:
            selected.append(m)
            seen.add(m)

    if not selected:
        raise ValueError("No valid spectra modalities were selected.")

    unsupported = [m for m in selected if m not in SUPPORTED_SPECTRA_MODALITIES]
    if unsupported:
        raise ValueError(
            f"Unsupported modalities: {unsupported}. Supported choices: {list(SUPPORTED_SPECTRA_MODALITIES)}"
        )

    return selected


def _build_multispectra_list(df: pd.DataFrame, modalities: list[str]) -> list[np.ndarray]:
    missing = [m for m in modalities if m not in df.columns]
    if missing:
        raise KeyError(f"Missing spectra columns in data file: {missing}")

    modality_values = [df[m].tolist() for m in modalities]
    spectra_list: list[np.ndarray] = []
    expected_len: int | None = None

    for channels in zip(*modality_values):
        one = [np.asarray(ch, dtype=np.float32).reshape(-1) for ch in channels]
        lengths = {arr.shape[0] for arr in one}
        if len(lengths) != 1:
            raise ValueError(f"Spectra length mismatch across modalities: {sorted(lengths)}")

        cur_len = int(one[0].shape[0])
        if expected_len is None:
            expected_len = cur_len
        elif cur_len != expected_len:
            raise ValueError(f"Inconsistent spectra length across samples: {cur_len} vs {expected_len}")

        spectra_list.append(np.stack(one, axis=0))

    return spectra_list


def _compute_channelwise_mean_std(spectra_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if len(spectra_list) == 0:
        raise ValueError("spectra_list is empty")

    n_channels = int(spectra_list[0].shape[0])
    sum_vec = np.zeros(n_channels, dtype=np.float64)
    sq_sum_vec = np.zeros(n_channels, dtype=np.float64)
    total_points = 0

    for x in spectra_list:
        if x.ndim != 2 or int(x.shape[0]) != n_channels:
            raise ValueError(f"Expected each spectra item with shape [C, L], got {x.shape}")
        sum_vec += x.sum(axis=1, dtype=np.float64)
        sq_sum_vec += np.square(x, dtype=np.float64).sum(axis=1)
        total_points += int(x.shape[1])

    if total_points <= 0:
        raise ValueError("Invalid spectra length when computing statistics.")

    mean = sum_vec / float(total_points)
    var = np.maximum(sq_sum_vec / float(total_points) - np.square(mean), 1e-12)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def _compute_channelwise_mean_std_with_preprocess(
    spectra_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    if len(spectra_list) == 0:
        raise ValueError("spectra_list is empty")

    n_channels = int(spectra_list[0].shape[0])
    sum_vec = np.zeros(n_channels, dtype=np.float64)
    sq_sum_vec = np.zeros(n_channels, dtype=np.float64)
    total_points = 0

    for x in spectra_list:
        if x.ndim != 2 or int(x.shape[0]) != n_channels:
            raise ValueError(f"Expected each spectra item with shape [C, L], got {x.shape}")
        xt = _apply_preprocess_transform(np.asarray(x, dtype=np.float32))
        sum_vec += xt.sum(axis=1, dtype=np.float64)
        sq_sum_vec += np.square(xt, dtype=np.float64).sum(axis=1)
        total_points += int(xt.shape[1])

    if total_points <= 0:
        raise ValueError("Invalid spectra length when computing statistics.")

    mean = sum_vec / float(total_points)
    var = np.maximum(sq_sum_vec / float(total_points) - np.square(mean), 1e-12)
    std = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def _apply_preprocess_transform(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, a_min=0.0, a_max=None))


def _compute_channelwise_location_scale(spectra_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return _compute_channelwise_mean_std_with_preprocess(spectra_list)


def compute_codebook_usage(
    indices: torch.Tensor,
    codebook_size: int,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float, int]:
    flat = indices.reshape(-1)

    if mask is not None:
        # RQ returns indices shaped [B, T, Q], while mask is [B, T].
        # Expand mask across quantizer axis so token validity is applied to all rounds.
        if indices.dim() == 3 and mask.dim() == 2:
            m = mask.unsqueeze(-1).expand_as(indices).reshape(-1).bool()
        else:
            m = mask.reshape(-1).bool()
        flat = flat[m]

    valid = flat[flat >= 0]

    if valid.numel() == 0:
        hist = torch.zeros(codebook_size, dtype=torch.float32)
        return hist, 0.0, 0.0, 0

    hist = torch.bincount(valid.to(torch.long).cpu(), minlength=codebook_size).to(torch.float32)
    active = int((hist > 0).sum().item())
    utilization = active / float(codebook_size)

    prob = hist / hist.sum().clamp_min(1.0)
    entropy = -(prob * (prob + 1e-12).log()).sum().item()
    perplexity = float(np.exp(entropy))
    return hist, utilization, perplexity, active


def summarize_usage(hist: torch.Tensor) -> tuple[float, float, int]:
    active = int((hist > 0).sum().item())
    utilization = active / float(hist.numel())
    prob = hist / hist.sum().clamp_min(1.0)
    entropy = -(prob * (prob + 1e-12).log()).sum().item()
    perplexity = float(np.exp(entropy))
    return utilization, perplexity, active


def compute_recon_losses(
    recon: torch.Tensor,
    target: torch.Tensor,
    recon_loss_type: str,
    recon_mse_weight: float,
    recon_cosine_weight: float,
    sobolev_alpha: float,
    sobolev_beta: float,
    sobolev_derivative_order: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_mse = F.mse_loss(recon, target)
    recon_mae = F.l1_loss(recon, target)

    recon_flat = recon.reshape(recon.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    cosine_sim = F.cosine_similarity(recon_flat, target_flat, dim=1, eps=1e-8)
    recon_cosine = (1.0 - cosine_sim).mean()

    # Finite differences along spectra axis for Sobolev terms.
    recon_d1 = recon[..., 1:] - recon[..., :-1]
    target_d1 = target[..., 1:] - target[..., :-1]
    recon_d1_mse = F.mse_loss(recon_d1, target_d1)

    recon_d2 = recon[..., 2:] - 2.0 * recon[..., 1:-1] + recon[..., :-2]
    target_d2 = target[..., 2:] - 2.0 * target[..., 1:-1] + target[..., :-2]
    recon_d2_mse = F.mse_loss(recon_d2, target_d2)

    grad_mse = recon_d1_mse if int(sobolev_derivative_order) == 1 else recon_d2_mse

    if recon_loss_type == "mse":
        recon_loss = recon_mse
    elif recon_loss_type == "cosine":
        recon_loss = recon_cosine
    elif recon_loss_type == "sobolev":
        alpha = float(max(0.0, sobolev_alpha))
        beta = float(max(0.0, sobolev_beta))
        denom = max(alpha + beta, 1e-8)
        recon_loss = (alpha * recon_mse + beta * grad_mse) / denom
    else:
        mse_w = float(max(0.0, recon_mse_weight))
        cos_w = float(max(0.0, recon_cosine_weight))
        denom = max(mse_w + cos_w, 1e-8)
        recon_loss = (mse_w * recon_mse + cos_w * recon_cosine) / denom

    return recon_loss, recon_mse, recon_mae, recon_cosine, grad_mse


def log_reconstruction_plot(
    model: SpectraVQVAE,
    loader: DataLoader,
    device: torch.device,
    swanlab_module,
    epoch: int,
    global_step: int,
    tag: str = "val/spectrum_reconstruction",
) -> None:
    if swanlab_module is None:
        return
    if plt is None:
        return

    try:
        batch = next(iter(loader))
    except StopIteration:
        return

    with torch.no_grad():
        spectra = batch["spectra"].to(device)
        clean_spectra = batch["clean_spectra"].to(device)
        recon, _, _, _, _ = model(spectra)

    spec_target = clean_spectra[0].detach().float().cpu().numpy().flatten()
    spec_recons = recon[0].detach().float().cpu().numpy().flatten()
    if spec_target.shape[0] != spec_recons.shape[0]:
        min_len = min(spec_target.shape[0], spec_recons.shape[0])
        spec_target = spec_target[:min_len]
        spec_recons = spec_recons[:min_len]

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(spec_target, label="target", linewidth=1.1)
    ax.plot(spec_recons, label="reconstruction", linewidth=1.0)
    ax.set_title(f"val epoch {epoch} sample 0")
    ax.set_xlabel("index")
    ax.set_ylabel("intensity (preprocessed+normalized)")
    ax.legend()
    fig.tight_layout()

    swanlab_module.log({tag: swanlab_module.Image(fig)}, step=global_step)
    plt.close(fig)


def evaluate_spectra_losses(
    model: SpectraVQVAE,
    loader: DataLoader,
    device: torch.device,
    codebook_size: int,
    recon_loss_weight: float,
    recon_loss_type: str,
    recon_mse_weight: float,
    recon_cosine_weight: float,
    sobolev_alpha: float,
    sobolev_beta: float,
    sobolev_derivative_order: int,
    vq_loss_weight: float,
    desc: str,
) -> dict[str, float]:
    total_loss = 0.0
    recon_total = 0.0
    recon_mse_total = 0.0
    recon_mae_total = 0.0
    recon_cosine_total = 0.0
    recon_grad_total = 0.0
    vq_total = 0.0
    usage_hist_total = torch.zeros(codebook_size, dtype=torch.float32)
    util_step_total = 0.0
    ppl_step_total = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False)
        for batch in pbar:
            spectra = batch["spectra"].to(device)
            clean_spectra = batch["clean_spectra"].to(device)

            recon, vq_loss, indices, enc_mask, _ = model(spectra)
            recon_loss, recon_mse, recon_mae, recon_cosine, recon_grad_mse = compute_recon_losses(
                recon=recon,
                target=clean_spectra,
                recon_loss_type=recon_loss_type,
                recon_mse_weight=recon_mse_weight,
                recon_cosine_weight=recon_cosine_weight,
                sobolev_alpha=sobolev_alpha,
                sobolev_beta=sobolev_beta,
                sobolev_derivative_order=sobolev_derivative_order,
            )
            loss = float(recon_loss_weight) * recon_loss + float(vq_loss_weight) * vq_loss

            usage_hist, usage_ratio, usage_ppl, _ = compute_codebook_usage(indices, codebook_size, mask=enc_mask)
            usage_hist_total += usage_hist
            util_step_total += usage_ratio
            ppl_step_total += usage_ppl

            total_loss += float(loss.item())
            recon_total += float(recon_loss.item())
            recon_mse_total += float(recon_mse.item())
            recon_mae_total += float(recon_mae.item())
            recon_cosine_total += float(recon_cosine.item())
            recon_grad_total += float(recon_grad_mse.item())
            vq_total += float(vq_loss.item())

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                recon=f"{recon_loss.item():.4f}",
                recon_mse=f"{recon_mse.item():.4f}",
                recon_cos=f"{recon_cosine.item():.4f}",
                recon_grad=f"{recon_grad_mse.item():.4f}",
                vq=f"{vq_loss.item():.4f}",
                util=f"{usage_ratio:.3f}",
            )

    steps = max(len(loader), 1)
    util_epoch, ppl_epoch, active_codes = summarize_usage(usage_hist_total)
    return {
        "loss": total_loss / steps,
        "recon_loss": recon_total / steps,
        "recon_mse": recon_mse_total / steps,
        "recon_mae": recon_mae_total / steps,
        "recon_cosine": recon_cosine_total / steps,
        "recon_grad_mse": recon_grad_total / steps,
        "vq_loss": vq_total / steps,
        "codebook_utilization_step_avg": util_step_total / steps,
        "codebook_perplexity_step_avg": ppl_step_total / steps,
        "codebook_utilization_epoch": util_epoch,
        "codebook_perplexity_epoch": ppl_epoch,
        "active_codes": float(active_codes),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_pickle(args.data_path)
    if args.max_pairs is not None:
        df = df.iloc[: args.max_pairs].reset_index(drop=True)

    selected_modalities = _parse_selected_modalities(args)
    spectra_list = _build_multispectra_list(df, selected_modalities)
    mean, std = _compute_channelwise_location_scale(
        spectra_list=spectra_list,
    )

    if str(args.spectra_preprocess) != "log1p_only":
        raise ValueError("This codepath only supports --spectra_preprocess log1p_only.")

    dataset = Stage2SpectraDataset(
        spectra_list=spectra_list,
        mean=mean,
        std=std,
        spectra_preprocess=args.spectra_preprocess,
        augment_seed=args.seed,
        spectra_point_perturb_ratio=args.spectra_point_perturb_ratio,
    )

    meta = {
        "num_samples": len(dataset),
        "input_length": int(spectra_list[0].shape[1]),
        "num_modalities": int(spectra_list[0].shape[0]),
        "spectra_modalities": selected_modalities,
        "spectra_preprocess": args.spectra_preprocess,
        "spec_mean": mean.tolist(),
        "spec_std": std.tolist(),
        "vq_codebook_size": int(args.vq_codebook_size),
        "vq_codebook_dim": None if args.vq_codebook_dim is None else int(args.vq_codebook_dim),
        "vq_num_quantizers": int(args.vq_num_quantizers),
    }

    train_indices, val_indices, test_indices = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=stage2_spectra_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=stage2_spectra_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=stage2_spectra_collate_fn,
    )

    spec_encoder = SpectraEncoder(
        input_length=meta["input_length"],
        num_modalities=meta["num_modalities"],
        patch_len=args.spec_patch_len,
        d_model=args.spec_d_model,
        nhead=args.spec_heads,
        num_layers=args.spec_layers,
        ffn_dim=args.spec_ffn_dim,
        dropout=args.spec_dropout,
    )
    spec_decoder = SpectraDecoder(
        output_length=meta["input_length"],
        num_modalities=meta["num_modalities"],
        patch_len=args.spec_patch_len,
        d_model=args.spec_d_model,
        nhead=args.spec_heads,
        num_layers=args.spec_decoder_layers,
        ffn_dim=args.spec_ffn_dim,
        dropout=args.spec_dropout,
    )

    model = SpectraVQVAE(
        spectra_encoder=spec_encoder,
        spectra_decoder=spec_decoder,
        d_model=args.spec_d_model,
        vq_codebook_size=args.vq_codebook_size,
        vq_codebook_dim=args.vq_codebook_dim,
        vq_commitment_weight=args.vq_commitment_weight,
        vq_decay=args.vq_decay,
        rq_num_quantizers=args.vq_num_quantizers,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = InverseSquareRootScheduler(optimizer, warmup_steps=args.warmup_steps, lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    try:
        import swanlab  # type: ignore
    except Exception as exc:
        raise RuntimeError("swanlab is required. Please install it in atomdisc env: pip install swanlab") from exc

    run = swanlab.init(
        project=args.swanlab_project,
        experiment_name=args.swanlab_experiment,
        config={
            **vars(args),
            **meta,
            "num_train_samples": len(train_indices),
            "num_val_samples": len(val_indices),
            "num_test_samples": len(test_indices),
        },
    )

    global_step = 0
    best_val_loss = float("inf")
    early_stop_counter = 0
    stage2_tag = "stage2-vqvae"

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch)
        dataset.set_randomized(True)
        model.train()

        train_loss_total = 0.0
        train_recon_total = 0.0
        train_recon_mse_total = 0.0
        train_recon_mae_total = 0.0
        train_recon_cosine_total = 0.0
        train_recon_grad_total = 0.0
        train_vq_total = 0.0
        train_usage_hist = torch.zeros(args.vq_codebook_size, dtype=torch.float32)
        train_util_total = 0.0
        train_ppl_total = 0.0

        train_pbar = tqdm(train_loader, desc=f"{stage2_tag}-train {epoch}/{args.epochs}", leave=False)
        for it, batch in enumerate(train_pbar, start=1):
            spectra = batch["spectra"].to(device)
            clean_spectra = batch["clean_spectra"].to(device)

            recon, vq_loss, indices, enc_mask, _ = model(spectra)
            recon_loss, recon_mse, recon_mae, recon_cosine, recon_grad_mse = compute_recon_losses(
                recon=recon,
                target=clean_spectra,
                recon_loss_type=args.recon_loss_type,
                recon_mse_weight=float(args.recon_mse_weight),
                recon_cosine_weight=float(args.recon_cosine_weight),
                sobolev_alpha=float(args.sobolev_alpha),
                sobolev_beta=float(args.sobolev_beta),
                sobolev_derivative_order=int(args.sobolev_derivative_order),
            )
            loss = float(args.recon_loss_weight) * recon_loss + float(args.vq_loss_weight) * vq_loss

            usage_hist, usage_ratio, usage_ppl, _ = compute_codebook_usage(
                indices,
                codebook_size=args.vq_codebook_size,
                mask=enc_mask,
            )
            train_usage_hist += usage_hist
            train_util_total += usage_ratio
            train_ppl_total += usage_ppl

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            current_lr = scheduler.step(global_step + 1)

            train_loss_total += float(loss.item())
            train_recon_total += float(recon_loss.item())
            train_recon_mse_total += float(recon_mse.item())
            train_recon_mae_total += float(recon_mae.item())
            train_recon_cosine_total += float(recon_cosine.item())
            train_recon_grad_total += float(recon_grad_mse.item())
            train_vq_total += float(vq_loss.item())

            train_pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                recon=f"{recon_loss.item():.4f}",
                recon_mse=f"{recon_mse.item():.4f}",
                recon_cos=f"{recon_cosine.item():.4f}",
                recon_grad=f"{recon_grad_mse.item():.4f}",
                vq=f"{vq_loss.item():.4f}",
                util=f"{usage_ratio:.3f}",
            )

            if it % args.log_every == 0:
                swanlab.log(
                    {
                        "train/loss_step": float(loss.item()),
                        "train/recon_loss_step": float(recon_loss.item()),
                        "train/recon_mse_step": float(recon_mse.item()),
                        "train/recon_mae_step": float(recon_mae.item()),
                        "train/recon_cosine_step": float(recon_cosine.item()),
                        "train/recon_grad_mse_step": float(recon_grad_mse.item()),
                        "train/vq_loss_step": float(vq_loss.item()),
                        "train/codebook_utilization_step": usage_ratio,
                        "train/codebook_perplexity_step": usage_ppl,
                        "train/lr": current_lr,
                        "epoch": epoch,
                    },
                    step=global_step,
                )
            global_step += 1

        model.eval()
        dataset.set_randomized(False)

        val_metrics = evaluate_spectra_losses(
            model=model,
            loader=val_loader,
            device=device,
            codebook_size=args.vq_codebook_size,
            recon_loss_weight=float(args.recon_loss_weight),
            recon_loss_type=args.recon_loss_type,
            recon_mse_weight=float(args.recon_mse_weight),
            recon_cosine_weight=float(args.recon_cosine_weight),
            sobolev_alpha=float(args.sobolev_alpha),
            sobolev_beta=float(args.sobolev_beta),
            sobolev_derivative_order=int(args.sobolev_derivative_order),
            vq_loss_weight=float(args.vq_loss_weight),
            desc=f"{stage2_tag}-val {epoch}/{args.epochs}",
        )

        log_reconstruction_plot(
            model=model,
            loader=val_loader,
            device=device,
            swanlab_module=swanlab,
            epoch=epoch,
            global_step=global_step,
        )

        train_steps = max(len(train_loader), 1)
        train_loss = train_loss_total / train_steps
        train_recon = train_recon_total / train_steps
        train_recon_mse = train_recon_mse_total / train_steps
        train_recon_mae = train_recon_mae_total / train_steps
        train_recon_cosine = train_recon_cosine_total / train_steps
        train_recon_grad = train_recon_grad_total / train_steps
        train_vq = train_vq_total / train_steps
        train_util_step_avg = train_util_total / train_steps
        train_ppl_step_avg = train_ppl_total / train_steps
        train_util_epoch, train_ppl_epoch, train_active_codes = summarize_usage(train_usage_hist)

        swanlab.log(
            {
                "epoch": epoch,
                "train/loss": train_loss,
                "train/recon_loss": train_recon,
                "train/recon_mse": train_recon_mse,
                "train/recon_mae": train_recon_mae,
                "train/recon_cosine": train_recon_cosine,
                "train/recon_grad_mse": train_recon_grad,
                "train/vq_loss": train_vq,
                "train/codebook_utilization_step_avg": train_util_step_avg,
                "train/codebook_perplexity_step_avg": train_ppl_step_avg,
                "train/codebook_utilization_epoch": train_util_epoch,
                "train/codebook_perplexity_epoch": train_ppl_epoch,
                "train/active_codes": int(train_active_codes),
                "val/loss": val_metrics["loss"],
                "val/recon_loss": val_metrics["recon_loss"],
                "val/recon_mse": val_metrics["recon_mse"],
                "val/recon_mae": val_metrics["recon_mae"],
                "val/recon_cosine": val_metrics["recon_cosine"],
                "val/recon_grad_mse": val_metrics["recon_grad_mse"],
                "val/vq_loss": val_metrics["vq_loss"],
                "val/codebook_utilization_step_avg": val_metrics["codebook_utilization_step_avg"],
                "val/codebook_perplexity_step_avg": val_metrics["codebook_perplexity_step_avg"],
                "val/codebook_utilization_epoch": val_metrics["codebook_utilization_epoch"],
                "val/codebook_perplexity_epoch": val_metrics["codebook_perplexity_epoch"],
                "val/active_codes": int(val_metrics["active_codes"]),
            },
            step=global_step,
        )

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "meta": meta,
        }

        torch.save(ckpt, os.path.join(args.save_dir, "latest.pt"))

        print(
            f"[Epoch {epoch:03d}] train_loss={train_loss:.6f} train_recon={train_recon:.6f} "
            f"train_recon_mse={train_recon_mse:.6f} train_recon_cos={train_recon_cosine:.6f} train_recon_grad={train_recon_grad:.6f} "
            f"train_recon_mae={train_recon_mae:.6f} train_vq={train_vq:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} val_recon={val_metrics['recon_loss']:.6f} "
            f"val_recon_mse={val_metrics['recon_mse']:.6f} val_recon_cos={val_metrics['recon_cosine']:.6f} val_recon_grad={val_metrics['recon_grad_mse']:.6f} "
            f"val_recon_mae={val_metrics['recon_mae']:.6f} val_vq={val_metrics['vq_loss']:.6f} "
            f"val_util={val_metrics['codebook_utilization_epoch']:.4f} val_ppl={val_metrics['codebook_perplexity_epoch']:.2f}"
        )

        if val_metrics["loss"] < (best_val_loss - float(args.early_stop_min_delta)):
            best_val_loss = val_metrics["loss"]
            early_stop_counter = 0
            torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))
        else:
            early_stop_counter += 1

        if early_stop_counter >= max(1, int(args.early_stop_patience)):
            print(
                f"Early stopping at epoch {epoch:03d}: "
                f"val loss did not improve for {early_stop_counter} rounds "
                f"(best={best_val_loss:.6f})."
            )
            break

    best_path = os.path.join(args.save_dir, "best.pt")
    latest_path = os.path.join(args.save_dir, "latest.pt")
    if not os.path.exists(best_path):
        if not os.path.exists(latest_path):
            raise RuntimeError("Neither best.pt nor latest.pt exists after training.")
        latest_ckpt = torch.load(latest_path, map_location="cpu")
        torch.save(latest_ckpt, best_path)

    best_ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(best_ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    test_metrics = evaluate_spectra_losses(
        model=model,
        loader=test_loader,
        device=device,
        codebook_size=args.vq_codebook_size,
        recon_loss_weight=float(args.recon_loss_weight),
        recon_loss_type=args.recon_loss_type,
        recon_mse_weight=float(args.recon_mse_weight),
        recon_cosine_weight=float(args.recon_cosine_weight),
        sobolev_alpha=float(args.sobolev_alpha),
        sobolev_beta=float(args.sobolev_beta),
        sobolev_derivative_order=int(args.sobolev_derivative_order),
        vq_loss_weight=float(args.vq_loss_weight),
        desc=f"{stage2_tag}-test(best)",
    )

    swanlab.log(
        {
            "test/loss": test_metrics["loss"],
            "test/recon_loss": test_metrics["recon_loss"],
            "test/recon_mse": test_metrics["recon_mse"],
            "test/recon_mae": test_metrics["recon_mae"],
            "test/recon_cosine": test_metrics["recon_cosine"],
            "test/recon_grad_mse": test_metrics["recon_grad_mse"],
            "test/vq_loss": test_metrics["vq_loss"],
            "test/codebook_utilization_step_avg": test_metrics["codebook_utilization_step_avg"],
            "test/codebook_perplexity_step_avg": test_metrics["codebook_perplexity_step_avg"],
            "test/codebook_utilization_epoch": test_metrics["codebook_utilization_epoch"],
            "test/codebook_perplexity_epoch": test_metrics["codebook_perplexity_epoch"],
            "test/active_codes": int(test_metrics["active_codes"]),
            "test/best_epoch": int(best_ckpt.get("epoch", -1)),
        },
        step=global_step,
    )

    print(
        f"[Test best@{int(best_ckpt.get('epoch', -1)):03d}] "
        f"test_loss={test_metrics['loss']:.6f} test_recon={test_metrics['recon_loss']:.6f} "
        f"test_recon_mse={test_metrics['recon_mse']:.6f} test_recon_cos={test_metrics['recon_cosine']:.6f} test_recon_grad={test_metrics['recon_grad_mse']:.6f} "
        f"test_recon_mae={test_metrics['recon_mae']:.6f} test_vq={test_metrics['vq_loss']:.6f} "
        f"test_util={test_metrics['codebook_utilization_epoch']:.4f} "
        f"test_ppl={test_metrics['codebook_perplexity_epoch']:.2f}"
    )

    run.finish()


if __name__ == "__main__":
    main()
