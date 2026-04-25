from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from ogb.utils import smiles2graph
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from models.smiles_augment import generate_equivalent_smiles


@dataclass
class MolGraphMeta:
    num_samples: int
    num_atom_features: int
    num_bond_features: int
    num_atom_types: int
    num_bond_types: int
    max_num_nodes: int


class MolGraphDataset(Dataset):
    def __init__(
        self,
        pkl_path: str,
        smiles_col: str = "smiles",
        cache_path: str = "./data/cache/qm9_smiles_graph_cache.pt",
        max_samples: int | None = None,
        force_rebuild_cache: bool = False,
        num_equiv_smiles: int = 1,
        augment_seed: int = 42,
    ) -> None:
        super().__init__()

        self.num_equiv_smiles = max(1, int(num_equiv_smiles))
        self.augment_seed = int(augment_seed)
        self._epoch = 0
        self._randomized = False

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)

        cache_available = os.path.exists(cache_path) and not force_rebuild_cache
        if cache_available:
            payload = torch.load(cache_path, map_location="cpu")
            cached_equiv = int(payload.get("cache_settings", {}).get("num_equiv_smiles", 1))

            if cached_equiv < self.num_equiv_smiles:
                cache_available = False
            else:
                samples = payload["samples"]
                if self.num_equiv_smiles < cached_equiv:
                    trimmed_samples = []
                    for sample in samples:
                        variants = sample["variants"]
                        trimmed_samples.append(
                            {
                                **sample,
                                "variants": variants[: self.num_equiv_smiles],
                            }
                        )
                    samples = trimmed_samples

                self.samples = samples
                self.meta = MolGraphMeta(**payload["meta"])

        if not cache_available:
            df = pd.read_pickle(pkl_path)
            if smiles_col not in df.columns:
                raise ValueError(f"Column '{smiles_col}' not found in {pkl_path}.")

            smiles_list = df[smiles_col].tolist()
            if max_samples is not None:
                smiles_list = smiles_list[:max_samples]

            samples = []
            max_num_nodes = 0
            max_atom_type = 0
            max_bond_type = 0
            atom_feat_dim = None
            bond_feat_dim = None

            for idx, smi in enumerate(tqdm(smiles_list, desc="smiles2graph", leave=False)):
                aug_smiles = generate_equivalent_smiles(
                    smi,
                    max_count=self.num_equiv_smiles,
                    seed=self.augment_seed + idx,
                )

                variants = []
                for one_smi in aug_smiles:
                    g = smiles2graph(one_smi)

                    node_feat = np.asarray(g["node_feat"], dtype=np.int64)
                    edge_index = np.asarray(g["edge_index"], dtype=np.int64)
                    edge_feat = np.asarray(g["edge_feat"], dtype=np.int64)

                    if atom_feat_dim is None:
                        atom_feat_dim = int(node_feat.shape[1])
                    if bond_feat_dim is None:
                        bond_feat_dim = int(edge_feat.shape[1])

                    atom_type = node_feat[:, 0].astype(np.int64)
                    bond_type = (edge_feat[:, 0] + 1).astype(np.int64)

                    max_num_nodes = max(max_num_nodes, int(g["num_nodes"]))
                    max_atom_type = max(max_atom_type, int(atom_type.max()) if atom_type.size > 0 else 0)
                    max_bond_type = max(max_bond_type, int(bond_type.max()) if bond_type.size > 0 else 0)

                    variants.append(
                        {
                            "num_nodes": int(g["num_nodes"]),
                            "node_feat": node_feat,
                            "atom_type": atom_type,
                            "edge_index": edge_index,
                            "edge_feat": edge_feat,
                            "bond_type": bond_type,
                            "smiles": one_smi,
                        }
                    )

                samples.append({"variants": variants})

            if atom_feat_dim is None or bond_feat_dim is None:
                raise RuntimeError("No valid samples were processed from smiles column.")

            meta = MolGraphMeta(
                num_samples=len(samples),
                num_atom_features=atom_feat_dim,
                num_bond_features=bond_feat_dim,
                num_atom_types=max_atom_type + 1,
                num_bond_types=max_bond_type + 1,
                max_num_nodes=max_num_nodes,
            )

            payload = {
                "samples": samples,
                "meta": meta.__dict__,
                "cache_settings": {
                    "num_equiv_smiles": self.num_equiv_smiles,
                    "augment_seed": self.augment_seed,
                },
            }
            torch.save(payload, cache_path)

            self.samples = samples
            self.meta = meta

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def set_randomized(self, randomized: bool) -> None:
        self._randomized = bool(randomized)

    def _choose_variant(self, idx: int) -> int:
        variants = self.samples[idx]["variants"]
        if len(variants) <= 1 or not self._randomized:
            return 0

        seed = self.augment_seed + self._epoch * 1000003 + idx * 9176
        g = torch.Generator().manual_seed(seed)
        return int(torch.randint(0, len(variants), (1,), generator=g).item())

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        variant_idx = self._choose_variant(idx)
        s = self.samples[idx]["variants"][variant_idx]
        return {
            "num_nodes": torch.tensor(s["num_nodes"], dtype=torch.long),
            "node_feat": torch.from_numpy(s["node_feat"]).long(),
            "atom_type": torch.from_numpy(s["atom_type"]).long(),
            "edge_index": torch.from_numpy(s["edge_index"]).long(),
            "edge_feat": torch.from_numpy(s["edge_feat"]).long(),
            "bond_type": torch.from_numpy(s["bond_type"]).long(),
        }


class MolBatch(dict):
    pass


def mol_collate_fn(batch: list[dict[str, torch.Tensor]]) -> MolBatch:
    batch_size = len(batch)
    max_nodes = max(int(item["num_nodes"].item()) for item in batch)

    atom_feat_dim = int(batch[0]["node_feat"].shape[-1])
    bond_feat_dim = int(batch[0]["edge_feat"].shape[-1])

    atom_feat = torch.zeros(batch_size, max_nodes, atom_feat_dim, dtype=torch.long)
    atom_type = torch.zeros(batch_size, max_nodes, dtype=torch.long)
    atom_mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)

    bond_feat = torch.zeros(batch_size, max_nodes, max_nodes, bond_feat_dim, dtype=torch.long)
    bond_type = torch.zeros(batch_size, max_nodes, max_nodes, dtype=torch.long)

    for b, item in enumerate(batch):
        n = int(item["num_nodes"].item())
        atom_feat[b, :n] = item["node_feat"]
        atom_type[b, :n] = item["atom_type"]
        atom_mask[b, :n] = True

        src = item["edge_index"][0]
        dst = item["edge_index"][1]

        bond_feat[b, src, dst] = item["edge_feat"]
        bond_type[b, src, dst] = item["bond_type"]

    adj_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)
    eye = torch.eye(max_nodes, dtype=torch.bool).unsqueeze(0)
    adj_mask = adj_mask & (~eye)

    return MolBatch(
        atom_feat=atom_feat,
        atom_type=atom_type,
        atom_mask=atom_mask,
        bond_feat=bond_feat,
        bond_type=bond_type,
        adj_mask=adj_mask,
    )
