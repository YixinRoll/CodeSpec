from __future__ import annotations

import torch


def compute_atoms_error(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_chosen = torch.argmax(pred, dim=-1)
    diff = (pred_chosen != target) & mask
    error = diff.sum(dim=-1)
    return error.float()


def compute_adj_error(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_chosen = torch.argmax(pred, dim=-1)
    diff = (pred_chosen != target) & mask
    denom = mask.sum(dim=(-1, -2)).clamp_min(1)
    error = diff.sum(dim=(-1, -2)).float() / denom.float()
    return error.float()


def compute_bonds_error(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred_chosen = torch.argmax(pred, dim=1) * mask
    error = torch.sum(pred_chosen != target, dim=(-1, -2)).float()
    return error


class ReconstructionRateMeter:
    def __init__(self) -> None:
        self.rec_rate = 0.0
        self.total = 0.0

    def reset(self) -> None:
        self.rec_rate = 0.0
        self.total = 0.0

    def update(
        self,
        preds: tuple[torch.Tensor, torch.Tensor],
        targets: tuple[torch.Tensor, torch.Tensor],
        masks: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        p_atoms, p_bonds = preds
        t_atoms, t_bonds = targets
        atoms_mask, adjs_mask = masks

        atoms_error = compute_atoms_error(p_atoms, t_atoms, atoms_mask)
        # compute_bonds_error expects [B, C, N, N], while model outputs [B, N, N, C]
        adj_error = compute_bonds_error(p_bonds.permute(0, 3, 1, 2), t_bonds, adjs_mask)
        error = atoms_error + adj_error

        rec_rate = torch.mean(torch.where(error != 0, 0.0, 1.0))
        self.rec_rate += float(rec_rate.item())
        self.total += 1.0

    @property
    def value(self) -> float:
        if self.total == 0:
            return 0.0
        return self.rec_rate / self.total
