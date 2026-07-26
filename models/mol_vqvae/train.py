# Paper Section 3.2: Stage 1 - Molecular Graph Tokenization.
# The staged training schedule is described in Paper Section 3.5.
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.mol_vqvae.dataset import MolGraphDataset, mol_collate_fn
from models.mol_vqvae.metrics import ReconstructionRateMeter
from models.mol_vqvae.model import MolGraphVQVAE
from models.spec2mol_three_stage.split_utils import deterministic_train_val_test_indices


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_codebook_usage(indices: torch.Tensor, codebook_size: int) -> tuple[torch.Tensor, float, float, int]:
    flat = indices.reshape(-1)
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


def reconstruction_loss(
    atom_logits: torch.Tensor,
    bond_logits: torch.Tensor,
    atom_target: torch.Tensor,
    bond_target: torch.Tensor,
    atom_mask: torch.Tensor,
    adj_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    atom_ce = F.cross_entropy(atom_logits.transpose(1, 2), atom_target, reduction="none")
    atom_loss = atom_ce[atom_mask].mean()

    flat_bond_logits = bond_logits.reshape(-1, bond_logits.shape[-1])
    flat_bond_target = bond_target.reshape(-1)
    flat_adj_mask = adj_mask.reshape(-1)

    bond_ce = F.cross_entropy(flat_bond_logits, flat_bond_target, reduction="none")
    bond_loss = bond_ce[flat_adj_mask].mean()

    return atom_loss + bond_loss, atom_loss, bond_loss


def evaluate_reconstruction_split(
    model: MolGraphVQVAE,
    loader: DataLoader,
    device: torch.device,
    codebook_size: int,
    vq_loss_weight: float,
    desc: str,
) -> dict[str, float]:
    meter = ReconstructionRateMeter()
    recon_total = 0.0
    atom_total = 0.0
    bond_total = 0.0
    vq_total = 0.0
    total_loss_sum = 0.0

    usage_hist_total = torch.zeros(codebook_size, dtype=torch.float32)
    util_step_total = 0.0
    ppl_step_total = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False)
        for batch in pbar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            outputs = model(batch)
            atom_logits = outputs["atom_logits"]
            bond_logits = outputs["bond_logits"]
            vq_loss = outputs["vq_loss"]
            vq_indices = outputs["vq_indices"]

            recon_loss, atom_loss, bond_loss = reconstruction_loss(
                atom_logits=atom_logits,
                bond_logits=bond_logits,
                atom_target=batch["atom_type"],
                bond_target=batch["bond_type"],
                atom_mask=batch["atom_mask"],
                adj_mask=batch["adj_mask"],
            )
            total_loss = recon_loss + vq_loss_weight * vq_loss

            meter.update(
                preds=(atom_logits, bond_logits),
                targets=(batch["atom_type"], batch["bond_type"]),
                masks=(batch["atom_mask"], batch["adj_mask"]),
            )

            usage_hist, usage_ratio, usage_ppl, _ = compute_codebook_usage(vq_indices, codebook_size)
            usage_hist_total += usage_hist
            util_step_total += usage_ratio
            ppl_step_total += usage_ppl

            recon_total += float(recon_loss.item())
            atom_total += float(atom_loss.item())
            bond_total += float(bond_loss.item())
            vq_total += float(vq_loss.item() if torch.is_tensor(vq_loss) else vq_loss)
            total_loss_sum += float(total_loss.item())

            pbar.set_postfix(
                recon=f"{recon_loss.item():.4f}",
                atom=f"{atom_loss.item():.4f}",
                bond=f"{bond_loss.item():.4f}",
                util=f"{usage_ratio:.3f}",
            )

    steps = max(len(loader), 1)
    util_epoch, ppl_epoch, active_codes = summarize_usage(usage_hist_total)

    return {
        "recon_loss": recon_total / steps,
        "atom_loss": atom_total / steps,
        "bond_loss": bond_total / steps,
        "vq_loss": vq_total / steps,
        "total_loss": total_loss_sum / steps,
        "rec_rate": meter.value,
        "codebook_utilization_step_avg": util_step_total / steps,
        "codebook_perplexity_step_avg": ppl_step_total / steps,
        "codebook_utilization_epoch": util_epoch,
        "codebook_perplexity_epoch": ppl_epoch,
        "active_codes": float(active_codes),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train molecular-graph VQ-VAE")

    parser.add_argument("--data_path", type=str, default="./data/qm9s_data_df_all_spectra_smiles.pkl")
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--cache_path", type=str, default="./data/cache/qm9_smiles_graph_cache.pt")
    parser.add_argument("--force_rebuild_cache", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--num_equiv_smiles", type=int, default=16) # 8

    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=8) # 4
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--val_ratio", type=float, default=0.05)

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--enc_layers", type=int, default=6)
    parser.add_argument("--dec_layers", type=int, default=5)
    parser.add_argument("--gru_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--codebook_size", type=int, default=1024)
    parser.add_argument("--commitment_weight", type=float, default=0.25)
    parser.add_argument("--vq_loss_weight", type=float, default=1.0)

    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_dir", type=str, default="./models/mol_vqvae/checkpoints")

    parser.add_argument("--swanlab_project", type=str, default="VQFinal_Stage1")
    parser.add_argument("--swanlab_experiment", type=str, default="graph-vqvae")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MolGraphDataset(
        pkl_path=args.data_path,
        smiles_col=args.smiles_col,
        cache_path=args.cache_path,
        max_samples=args.max_samples,
        force_rebuild_cache=args.force_rebuild_cache,
        num_equiv_smiles=args.num_equiv_smiles,
        augment_seed=args.seed,
    )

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
        collate_fn=mol_collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=mol_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=mol_collate_fn,
    )

    model = MolGraphVQVAE(
        num_atom_types=dataset.meta.num_atom_types,
        num_bond_types=dataset.meta.num_bond_types,
        max_num_nodes=dataset.meta.max_num_nodes,
        d_model=args.d_model,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dropout=args.dropout,
        codebook_size=args.codebook_size,
        commitment_weight=args.commitment_weight,
        gru_layers=args.gru_layers,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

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
            "num_train_samples": len(train_indices),
            "num_val_samples": len(val_indices),
            "num_test_samples": len(test_indices),
            "num_atom_types": dataset.meta.num_atom_types,
            "num_bond_types": dataset.meta.num_bond_types,
            "max_num_nodes": dataset.meta.max_num_nodes,
            "num_atom_features": dataset.meta.num_atom_features,
            "num_bond_features": dataset.meta.num_bond_features,
        },
    )

    global_step = 0
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch)
        dataset.set_randomized(True)
        model.train()

        train_meter = ReconstructionRateMeter()
        train_recon_total = 0.0
        train_atom_total = 0.0
        train_bond_total = 0.0
        train_vq_total = 0.0
        train_total = 0.0

        train_usage_hist = torch.zeros(args.codebook_size, dtype=torch.float32)
        train_util_total = 0.0
        train_ppl_total = 0.0

        train_pbar = tqdm(train_loader, desc=f"train {epoch}/{args.epochs}", leave=False)
        for it, batch in enumerate(train_pbar, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            outputs = model(batch)
            atom_logits = outputs["atom_logits"]
            bond_logits = outputs["bond_logits"]
            vq_loss = outputs["vq_loss"]
            vq_indices = outputs["vq_indices"]

            recon_loss, atom_loss, bond_loss = reconstruction_loss(
                atom_logits=atom_logits,
                bond_logits=bond_logits,
                atom_target=batch["atom_type"],
                bond_target=batch["bond_type"],
                atom_mask=batch["atom_mask"],
                adj_mask=batch["adj_mask"],
            )

            total_loss = recon_loss + args.vq_loss_weight * vq_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            train_meter.update(
                preds=(atom_logits.detach(), bond_logits.detach()),
                targets=(batch["atom_type"], batch["bond_type"]),
                masks=(batch["atom_mask"], batch["adj_mask"]),
            )

            usage_hist, usage_ratio, usage_ppl, _ = compute_codebook_usage(vq_indices, args.codebook_size)
            train_usage_hist += usage_hist
            train_util_total += usage_ratio
            train_ppl_total += usage_ppl

            train_recon_total += float(recon_loss.item())
            train_atom_total += float(atom_loss.item())
            train_bond_total += float(bond_loss.item())
            train_vq_total += float(vq_loss.item() if torch.is_tensor(vq_loss) else vq_loss)
            train_total += float(total_loss.item())

            train_pbar.set_postfix(
                recon=f"{recon_loss.item():.4f}",
                atom=f"{atom_loss.item():.4f}",
                bond=f"{bond_loss.item():.4f}",
                util=f"{usage_ratio:.3f}",
            )

            if it % args.log_every == 0:
                swanlab.log(
                    {
                        "train/recon_loss_step": float(recon_loss.item()),
                        "train/atom_loss_step": float(atom_loss.item()),
                        "train/bond_loss_step": float(bond_loss.item()),
                        "train/vq_loss_step": float(vq_loss.item() if torch.is_tensor(vq_loss) else vq_loss),
                        "train/total_loss_step": float(total_loss.item()),
                        "train/rec_rate_step": train_meter.value,
                        "train/codebook_utilization_step": usage_ratio,
                        "train/codebook_perplexity_step": usage_ppl,
                        "train/lr": optimizer.param_groups[0]["lr"],
                        "epoch": epoch,
                    },
                    step=global_step,
                )
            global_step += 1

        model.eval()
        dataset.set_randomized(False)
        val_metrics = evaluate_reconstruction_split(
            model=model,
            loader=val_loader,
            device=device,
            codebook_size=args.codebook_size,
            vq_loss_weight=args.vq_loss_weight,
            desc=f"val {epoch}/{args.epochs}",
        )

        train_steps = max(len(train_loader), 1)

        train_recon = train_recon_total / train_steps
        train_atom = train_atom_total / train_steps
        train_bond = train_bond_total / train_steps
        train_vq = train_vq_total / train_steps
        train_loss = train_total / train_steps

        val_recon = val_metrics["recon_loss"]
        val_atom = val_metrics["atom_loss"]
        val_bond = val_metrics["bond_loss"]
        val_vq = val_metrics["vq_loss"]
        val_loss = val_metrics["total_loss"]

        train_util_step_avg = train_util_total / train_steps
        train_ppl_step_avg = train_ppl_total / train_steps
        train_util_epoch, train_ppl_epoch, train_active_codes = summarize_usage(train_usage_hist)

        val_util_step_avg = val_metrics["codebook_utilization_step_avg"]
        val_ppl_step_avg = val_metrics["codebook_perplexity_step_avg"]
        val_util_epoch = val_metrics["codebook_utilization_epoch"]
        val_ppl_epoch = val_metrics["codebook_perplexity_epoch"]
        val_active_codes = int(val_metrics["active_codes"])

        metrics = {
            "epoch": epoch,
            "train/recon_loss": train_recon,
            "train/atom_loss": train_atom,
            "train/bond_loss": train_bond,
            "train/vq_loss": train_vq,
            "train/total_loss": train_loss,
            "train/rec_rate": train_meter.value,
            "train/codebook_utilization_step_avg": train_util_step_avg,
            "train/codebook_perplexity_step_avg": train_ppl_step_avg,
            "train/codebook_utilization_epoch": train_util_epoch,
            "train/codebook_perplexity_epoch": train_ppl_epoch,
            "train/active_codes": train_active_codes,
            "val/recon_loss": val_recon,
            "val/atom_loss": val_atom,
            "val/bond_loss": val_bond,
            "val/vq_loss": val_vq,
            "val/total_loss": val_loss,
            "val/rec_rate": val_metrics["rec_rate"],
            "val/codebook_utilization_step_avg": val_util_step_avg,
            "val/codebook_perplexity_step_avg": val_ppl_step_avg,
            "val/codebook_utilization_epoch": val_util_epoch,
            "val/codebook_perplexity_epoch": val_ppl_epoch,
            "val/active_codes": val_active_codes,
        }
        swanlab.log(metrics, step=global_step)

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "meta": dataset.meta.__dict__,
        }

        latest_path = os.path.join(args.save_dir, "latest.pt")
        torch.save(ckpt, latest_path)

        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(args.save_dir, "best.pt")
            torch.save(ckpt, best_path)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_total={train_loss:.6f} train_recon={train_recon:.6f} "
            f"train_atom={train_atom:.6f} train_bond={train_bond:.6f} train_vq={train_vq:.6f} "
            f"train_rec_rate={train_meter.value:.4f} | "
            f"val_total={val_loss:.6f} val_recon={val_recon:.6f} "
            f"val_atom={val_atom:.6f} val_bond={val_bond:.6f} val_vq={val_vq:.6f} "
            f"val_rec_rate={val_metrics['rec_rate']:.4f} | "
            f"val_util={val_util_epoch:.4f} val_ppl={val_ppl_epoch:.2f}"
        )

    dataset.set_randomized(False)
    best_path = os.path.join(args.save_dir, "best.pt")
    best_ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(best_ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    test_metrics = evaluate_reconstruction_split(
        model=model,
        loader=test_loader,
        device=device,
        codebook_size=args.codebook_size,
        vq_loss_weight=args.vq_loss_weight,
        desc="test(best)",
    )

    swanlab.log(
        {
            "test/recon_loss": test_metrics["recon_loss"],
            "test/atom_loss": test_metrics["atom_loss"],
            "test/bond_loss": test_metrics["bond_loss"],
            "test/vq_loss": test_metrics["vq_loss"],
            "test/total_loss": test_metrics["total_loss"],
            "test/rec_rate": test_metrics["rec_rate"],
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
        f"test_total={test_metrics['total_loss']:.6f} test_recon={test_metrics['recon_loss']:.6f} "
        f"test_atom={test_metrics['atom_loss']:.6f} test_bond={test_metrics['bond_loss']:.6f} "
        f"test_vq={test_metrics['vq_loss']:.6f} test_rec_rate={test_metrics['rec_rate']:.4f} | "
        f"test_util={test_metrics['codebook_utilization_epoch']:.4f} "
        f"test_ppl={test_metrics['codebook_perplexity_epoch']:.2f}"
    )

    run.finish()


if __name__ == "__main__":
    main()
