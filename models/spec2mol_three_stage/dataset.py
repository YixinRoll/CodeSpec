from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


SUPPORTED_SPECTRA_PREPROCESS = (
    "log1p_only",
)


def _apply_preprocess_transform(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "log1p_only":
        return np.log1p(np.clip(x, a_min=0.0, a_max=None))
    raise ValueError(
        f"Unsupported spectra_preprocess={mode}. Supported choices: {list(SUPPORTED_SPECTRA_PREPROCESS)}"
    )


@dataclass
class Stage2Sample:
    spectra: torch.Tensor
    clean_spectra: torch.Tensor
    mol_tokens: torch.Tensor


class Stage2Dataset(Dataset):
    def __init__(
        self,
        spectra_list: list[np.ndarray],
        mol_token_variants: list[list[torch.Tensor]] | list[torch.Tensor],
        mean: float | list[float] | np.ndarray,
        std: float | list[float] | np.ndarray,
        spectra_preprocess: str = "log1p_only",
        augment_seed: int = 42,
        spectra_point_perturb_ratio: float = 0.0,
    ) -> None:
        assert len(spectra_list) == len(mol_token_variants)
        self.spectra_list = spectra_list
        self.mol_token_variants = []
        for entry in mol_token_variants:
            if isinstance(entry, list):
                self.mol_token_variants.append([torch.as_tensor(x).long() for x in entry])
            else:
                self.mol_token_variants.append([torch.as_tensor(entry).long()])
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1, 1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1, 1)
        if mean_arr.shape != std_arr.shape:
            raise ValueError(f"mean/std shape mismatch: {mean_arr.shape} vs {std_arr.shape}")
        self.mean = mean_arr
        self.std = std_arr
        self.spectra_preprocess = str(spectra_preprocess)
        if self.spectra_preprocess not in SUPPORTED_SPECTRA_PREPROCESS:
            raise ValueError(
                f"Unsupported spectra_preprocess={self.spectra_preprocess}. "
                f"Supported choices: {list(SUPPORTED_SPECTRA_PREPROCESS)}"
            )
        self.augment_seed = int(augment_seed)
        self.spectra_point_perturb_ratio = float(max(0.0, spectra_point_perturb_ratio))
        self._epoch = 0
        self._randomized = False

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_randomized(self, randomized: bool) -> None:
        self._randomized = bool(randomized)

    def _choose_variant(self, idx: int) -> int:
        variants = self.mol_token_variants[idx]
        if len(variants) <= 1 or not self._randomized:
            return 0

        seed = self.augment_seed + self._epoch * 1000003 + idx * 9176
        g = torch.Generator().manual_seed(seed)
        return int(torch.randint(0, len(variants), (1,), generator=g).item())

    def __len__(self) -> int:
        return len(self.spectra_list)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        raw_spectra = np.asarray(self.spectra_list[idx], dtype=np.float32)
        if raw_spectra.ndim == 1:
            raw_spectra = raw_spectra.reshape(1, -1)
        elif raw_spectra.ndim != 2:
            raise ValueError(f"Expected spectra with ndim 1 or 2, got shape {raw_spectra.shape}")

        clean_spectra = raw_spectra.copy()
        spectra = raw_spectra.copy()

        # Apply point-wise multiplicative noise only for training-time randomized sampling.
        if self._randomized and self.spectra_point_perturb_ratio > 0.0:
            seed = self.augment_seed + self._epoch * 1000003 + idx * 9176 + 137
            rng = np.random.default_rng(seed)
            ratio = self.spectra_point_perturb_ratio
            noise = rng.uniform(-ratio, ratio, size=spectra.shape).astype(np.float32)
            spectra = spectra * (1.0 + noise)

        if self.mean.shape[0] == 1 and spectra.shape[0] > 1:
            mean = np.repeat(self.mean, spectra.shape[0], axis=0)
            std = np.repeat(self.std, spectra.shape[0], axis=0)
        else:
            mean = self.mean
            std = self.std

        if mean.shape[0] != spectra.shape[0]:
            raise ValueError(
                f"Spectra channel mismatch: stats channels={mean.shape[0]}, spectra channels={spectra.shape[0]}"
            )

        spectra = _apply_preprocess_transform(spectra, self.spectra_preprocess)
        clean_spectra = _apply_preprocess_transform(clean_spectra, self.spectra_preprocess)

        spectra = ((spectra - mean) / (std + 1e-8)).astype(np.float32, copy=False)
        clean_spectra = ((clean_spectra - mean) / (std + 1e-8)).astype(np.float32, copy=False)

        return {
            "spectra": torch.from_numpy(spectra),
            "clean_spectra": torch.from_numpy(clean_spectra),
            "mol_tokens": self.mol_token_variants[idx][self._choose_variant(idx)].long(),
        }


class Stage2Batch(dict):
    pass


def stage2_collate_fn(batch: list[dict[str, torch.Tensor]], pad_id: int = 0) -> Stage2Batch:
    bsz = len(batch)
    num_modalities = int(batch[0]["spectra"].shape[0])
    spec_len = int(batch[0]["spectra"].shape[1])

    tgt_lens = [int(item["mol_tokens"].shape[0]) for item in batch]
    max_tgt = max(tgt_lens)

    spectra = torch.zeros((bsz, num_modalities, spec_len), dtype=torch.float32)
    clean_spectra = torch.zeros((bsz, num_modalities, spec_len), dtype=torch.float32)
    labels = torch.full((bsz, max_tgt), -100, dtype=torch.long)
    target_ids = torch.full((bsz, max_tgt), pad_id, dtype=torch.long)
    target_mask = torch.zeros((bsz, max_tgt), dtype=torch.bool)

    for i, item in enumerate(batch):
        spectra[i] = item["spectra"]
        clean_spectra[i] = item["clean_spectra"]
        tgt = item["mol_tokens"]

        labels[i, : tgt.shape[0]] = tgt
        target_ids[i, : tgt.shape[0]] = tgt
        target_mask[i, : tgt.shape[0]] = True

    return Stage2Batch(
        spectra=spectra,
        clean_spectra=clean_spectra,
        labels=labels,
        target_ids=target_ids,
        target_mask=target_mask,
    )


class Stage2SpectraDataset(Dataset):
    def __init__(
        self,
        spectra_list: list[np.ndarray],
        mean: float | list[float] | np.ndarray,
        std: float | list[float] | np.ndarray,
        spectra_preprocess: str = "log1p_only",
        augment_seed: int = 42,
        spectra_point_perturb_ratio: float = 0.0,
    ) -> None:
        self.spectra_list = spectra_list
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1, 1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1, 1)
        if mean_arr.shape != std_arr.shape:
            raise ValueError(f"mean/std shape mismatch: {mean_arr.shape} vs {std_arr.shape}")
        self.mean = mean_arr
        self.std = std_arr
        self.spectra_preprocess = str(spectra_preprocess)
        if self.spectra_preprocess not in SUPPORTED_SPECTRA_PREPROCESS:
            raise ValueError(
                f"Unsupported spectra_preprocess={self.spectra_preprocess}. "
                f"Supported choices: {list(SUPPORTED_SPECTRA_PREPROCESS)}"
            )
        self.augment_seed = int(augment_seed)
        self.spectra_point_perturb_ratio = float(max(0.0, spectra_point_perturb_ratio))
        self._epoch = 0
        self._randomized = False

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_randomized(self, randomized: bool) -> None:
        self._randomized = bool(randomized)

    def __len__(self) -> int:
        return len(self.spectra_list)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        raw_spectra = np.asarray(self.spectra_list[idx], dtype=np.float32)
        if raw_spectra.ndim == 1:
            raw_spectra = raw_spectra.reshape(1, -1)
        elif raw_spectra.ndim != 2:
            raise ValueError(f"Expected spectra with ndim 1 or 2, got shape {raw_spectra.shape}")

        clean_spectra = raw_spectra.copy()
        spectra = raw_spectra.copy()

        if self._randomized and self.spectra_point_perturb_ratio > 0.0:
            seed = self.augment_seed + self._epoch * 1000003 + idx * 9176 + 137
            rng = np.random.default_rng(seed)
            ratio = self.spectra_point_perturb_ratio
            noise = rng.uniform(-ratio, ratio, size=spectra.shape).astype(np.float32)
            spectra = spectra * (1.0 + noise)

        if self.mean.shape[0] == 1 and spectra.shape[0] > 1:
            mean = np.repeat(self.mean, spectra.shape[0], axis=0)
            std = np.repeat(self.std, spectra.shape[0], axis=0)
        else:
            mean = self.mean
            std = self.std

        if mean.shape[0] != spectra.shape[0]:
            raise ValueError(
                f"Spectra channel mismatch: stats channels={mean.shape[0]}, spectra channels={spectra.shape[0]}"
            )

        spectra = _apply_preprocess_transform(spectra, self.spectra_preprocess)
        clean_spectra = _apply_preprocess_transform(clean_spectra, self.spectra_preprocess)

        spectra = ((spectra - mean) / (std + 1e-8)).astype(np.float32, copy=False)
        clean_spectra = ((clean_spectra - mean) / (std + 1e-8)).astype(np.float32, copy=False)

        return {
            "spectra": torch.from_numpy(spectra),
            "clean_spectra": torch.from_numpy(clean_spectra),
        }


class Stage2SpectraBatch(dict):
    pass


def stage2_spectra_collate_fn(batch: list[dict[str, torch.Tensor]]) -> Stage2SpectraBatch:
    bsz = len(batch)
    num_modalities = int(batch[0]["spectra"].shape[0])
    spec_len = int(batch[0]["spectra"].shape[1])

    spectra = torch.zeros((bsz, num_modalities, spec_len), dtype=torch.float32)
    clean_spectra = torch.zeros((bsz, num_modalities, spec_len), dtype=torch.float32)

    for i, item in enumerate(batch):
        spectra[i] = item["spectra"]
        clean_spectra[i] = item["clean_spectra"]

    return Stage2SpectraBatch(
        spectra=spectra,
        clean_spectra=clean_spectra,
    )
