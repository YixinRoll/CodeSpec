from __future__ import annotations

import math

import torch


def deterministic_train_val_test_indices(
    total_len: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int], list[int]]:
    if total_len <= 0:
        return [], [], []

    if train_ratio < 0.0 or val_ratio < 0.0:
        raise ValueError(f"train_ratio and val_ratio must be non-negative, got {train_ratio}, {val_ratio}")

    if train_ratio + val_ratio > 1.0:
        raise ValueError(f"train_ratio + val_ratio must be <= 1.0, got {train_ratio + val_ratio:.6f}")

    perm = torch.randperm(total_len, generator=torch.Generator().manual_seed(seed)).tolist()

    train_end = int(math.floor(total_len * train_ratio))
    val_count = int(math.floor(total_len * val_ratio))
    val_end = min(total_len, train_end + val_count)

    train_indices = perm[:train_end]
    val_indices = perm[train_end:val_end]
    test_indices = perm[val_end:]
    return train_indices, val_indices, test_indices


def deterministic_train_val_indices(total_len: int, train_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    if total_len <= 0:
        return [], []

    perm = torch.randperm(total_len, generator=torch.Generator().manual_seed(seed)).tolist()
    split = int(math.floor(total_len * train_ratio))
    train_indices = perm[:split]
    val_indices = perm[split:]
    return train_indices, val_indices
