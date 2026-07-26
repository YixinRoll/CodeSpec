# Paper Sections 3.4-3.5: Stage 3 - Cross-Codebook Translation and staged training.
from __future__ import annotations

import argparse
import os
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ogb.utils import smiles2graph
from rdkit import Chem, RDLogger
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.mol_vqvae.dataset import mol_collate_fn
from models.mol_vqvae.model import MolGraphVQVAE
from models.smiles_augment import generate_equivalent_smiles
from models.spec2mol_three_stage.dataset import Stage2Dataset, stage2_collate_fn
from models.spec2mol_three_stage.model import (
    SpecToMolStage3Translator,
    SpectraDecoder,
    SpectraEncoder,
    SpectraVQVAE,
    TranslatorSpecialTokens,
)
from models.spec2mol_three_stage.split_utils import deterministic_train_val_test_indices

RDLogger.DisableLog("rdApp.*")

BOND_TYPE_MAP = {
    "SINGLE": Chem.rdchem.BondType.SINGLE,
    "DOUBLE": Chem.rdchem.BondType.DOUBLE,
    "TRIPLE": Chem.rdchem.BondType.TRIPLE,
    "AROMATIC": Chem.rdchem.BondType.AROMATIC,
}

SUPPORTED_SPECTRA_MODALITIES = ("ir", "uv", "raman")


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
    parser = argparse.ArgumentParser(description="Stage3: train spectra->mol translator from frozen stage2 spectra VQVAE")

    parser.add_argument("--stage2_ckpt", type=str, default="./models/spec2mol_three_stage/checkpoints_stage2/best.pt")
    parser.add_argument("--mol_ckpt", type=str, default="./models/mol_vqvae/checkpoints/best.pt")
    parser.add_argument("--data_path", type=str, default="")
    parser.add_argument("--spectra_col", type=str, default="ir")
    parser.add_argument(
        "--spectra_modalities",
        type=str,
        default="",
        help="Comma-separated modalities to use, e.g. ir or ir,uv,raman. Empty means infer from stage2 ckpt.",
    )
    parser.add_argument("--smiles_col", type=str, default="smiles")

    parser.add_argument("--mol_token_cache_path", type=str, default="./data/cache/stage2_mol_token_new.pt")
    parser.add_argument("--force_rebuild_mol_tokens", action="store_true")
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--num_equiv_smiles", type=int, default=16)

    parser.add_argument("--batch_size", type=int, default=1024) # 640
    parser.add_argument("--epochs", type=int, default=520)
    parser.add_argument("--lr", type=float, default=1e-3) # 6e-4
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--weight_decay", type=float, default=1e-6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_ratio", type=float, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=0.12)
    parser.add_argument("--spectra_point_perturb_ratio", type=float, default=0.15)

    parser.add_argument("--finetune_stage2", action="store_true", help="Enable joint finetuning of stage2 spectra VQVAE.")

    parser.add_argument("--tl_d_model", type=int, default=256) # 448
    parser.add_argument("--tl_d_ff", type=int, default=1024) # 1792
    parser.add_argument("--tl_layers", type=int, default=8) # 12
    parser.add_argument("--tl_heads", type=int, default=8) # 14
    parser.add_argument("--tl_dropout", type=float, default=0.1)
    parser.add_argument(
        "--cross_attn_temperature",
        type=float,
        default=1.0,
        help="Softmax temperature for decoder cross-attention. 1.0 keeps default attention scaling.",
    )
    parser.add_argument("--num_beams", type=int, default=8)
    parser.add_argument(
        "--encoder_input_mode",
        type=str,
        default="vq_proj",
        choices=["vq_id_embedding", "vq_proj"],
        help="Encoder input to translator: use VQ token IDs (vq_id_embedding) or projected quantized vectors (vq_proj).",
    )

    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_dir", type=str, default="./models/spec2mol_three_stage/checkpoints_stage3")
    parser.add_argument("--early_stop_patience", type=int, default=15)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--stage3_eval_every", type=int, default=5)
    parser.add_argument("--stage3_eval_max_samples", type=int, default=None)

    parser.add_argument("--swanlab_project", type=str, default="VQFinal_Stage3")
    parser.add_argument("--swanlab_experiment", type=str, default="translator-vq-proj")

    return parser.parse_args()


def _parse_modalities_arg(value: str) -> list[str]:
    raw = [x.strip().lower() for x in str(value).split(",") if x.strip()]
    seen = set()
    out: list[str] = []
    for m in raw:
        if m not in seen:
            out.append(m)
            seen.add(m)

    if not out:
        raise ValueError("No valid modalities were parsed.")

    unsupported = [m for m in out if m not in SUPPORTED_SPECTRA_MODALITIES]
    if unsupported:
        raise ValueError(
            f"Unsupported modalities: {unsupported}. Supported choices: {list(SUPPORTED_SPECTRA_MODALITIES)}"
        )

    return out


def _resolve_selected_modalities(args: argparse.Namespace, stage2_ckpt: dict, df: pd.DataFrame) -> list[str]:
    if str(args.spectra_modalities).strip():
        selected = _parse_modalities_arg(args.spectra_modalities)
    else:
        selected = [str(x).strip().lower() for x in stage2_ckpt["meta"]["spectra_modalities"]]

    missing = [m for m in selected if m not in df.columns]
    if missing:
        raise KeyError(f"Missing spectra columns in data file: {missing}")

    expected_modalities = int(stage2_ckpt["meta"]["num_modalities"])
    if expected_modalities != len(selected):
        raise ValueError(
            f"Selected modalities count ({len(selected)}) does not match checkpoint num_modalities ({expected_modalities})."
        )

    return selected


def _build_multispectra_list(df: pd.DataFrame, modalities: list[str]) -> list[np.ndarray]:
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


def load_stage2_vqvae(path: str, device: torch.device) -> tuple[SpectraVQVAE, dict]:
    ckpt = torch.load(path, map_location="cpu")
    args = ckpt["args"]
    meta = ckpt["meta"]

    num_modalities = int(meta.get("num_modalities", 1))

    spec_encoder = SpectraEncoder(
        input_length=int(meta["input_length"]),
        num_modalities=num_modalities,
        patch_len=int(args["spec_patch_len"]),
        d_model=int(args["spec_d_model"]),
        nhead=int(args["spec_heads"]),
        num_layers=int(args["spec_layers"]),
        ffn_dim=int(args["spec_ffn_dim"]),
        dropout=float(args["spec_dropout"]),
    )
    spec_decoder = SpectraDecoder(
        output_length=int(meta["input_length"]),
        num_modalities=num_modalities,
        patch_len=int(args["spec_patch_len"]),
        d_model=int(args["spec_d_model"]),
        nhead=int(args["spec_heads"]),
        num_layers=int(args.get("spec_decoder_layers", args["spec_layers"])),
        ffn_dim=int(args["spec_ffn_dim"]),
        dropout=float(args["spec_dropout"]),
    )

    model = SpectraVQVAE(
        spectra_encoder=spec_encoder,
        spectra_decoder=spec_decoder,
        d_model=int(args["spec_d_model"]),
        vq_codebook_size=int(args.get("vq_codebook_size", meta.get("vq_codebook_size", 512))),
        vq_codebook_dim=args.get("vq_codebook_dim", meta.get("vq_codebook_dim", None)),
        vq_commitment_weight=float(args.get("vq_commitment_weight", 1.0)),
        vq_decay=float(args.get("vq_decay", 0.99)),
        rq_num_quantizers=int(args.get("vq_num_quantizers", meta.get("vq_num_quantizers", 1))),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    return model, ckpt


def load_mol_model(ckpt_path: str, device: torch.device) -> tuple[MolGraphVQVAE, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt["args"]
    meta = ckpt["meta"]

    model = MolGraphVQVAE(
        num_atom_types=meta["num_atom_types"],
        num_bond_types=meta["num_bond_types"],
        max_num_nodes=meta["max_num_nodes"],
        d_model=args["d_model"],
        num_encoder_layers=args["enc_layers"],
        num_decoder_layers=args["dec_layers"],
        dropout=args["dropout"],
        codebook_size=args["codebook_size"],
        commitment_weight=args["commitment_weight"],
        gru_layers=args["gru_layers"],
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    return model, ckpt


def encode_mol_tokens(model: MolGraphVQVAE, smiles: str, device: torch.device) -> torch.Tensor:
    g = smiles2graph(smiles)
    sample = {
        "num_nodes": torch.tensor(g["num_nodes"], dtype=torch.long),
        "node_feat": torch.from_numpy(np.asarray(g["node_feat"], dtype=np.int64)).long(),
        "atom_type": torch.from_numpy(np.asarray(g["node_feat"], dtype=np.int64)[:, 0]).long(),
        "edge_index": torch.from_numpy(np.asarray(g["edge_index"], dtype=np.int64)).long(),
        "edge_feat": torch.from_numpy(np.asarray(g["edge_feat"], dtype=np.int64)).long(),
        "bond_type": torch.from_numpy((np.asarray(g["edge_feat"], dtype=np.int64)[:, 0] + 1)).long(),
    }

    batch = mol_collate_fn([sample])
    batch = {k: v.to(device) for k, v in batch.items()}

    with torch.no_grad():
        atom_feat = batch["atom_feat"]
        atom_mask = batch["atom_mask"]
        bond_feat = batch["bond_feat"]
        edge_exists = batch["bond_type"] > 0

        bsz, n_nodes, _ = atom_feat.shape
        node = model.atom_encoder(atom_feat.reshape(-1, atom_feat.shape[-1])).reshape(bsz, n_nodes, model.d_model)
        edge_emb = model._make_edge_embeddings(bond_feat, edge_exists)

        for block in model.encoder_blocks:
            node = block(node, node_mask=atom_mask, adj_mask=edge_exists, edge_emb=edge_emb)

        z_e = model.encoder_norm(node)
        _, indices, _ = model.vq(z_e, mask=atom_mask)

    valid = atom_mask.squeeze(0)
    return indices.squeeze(0)[valid].cpu()


def build_or_load_stage3_data(
    args: argparse.Namespace,
    stage2_ckpt: dict,
    mol_model: MolGraphVQVAE,
    device: torch.device,
    seed: int,
    special: TranslatorSpecialTokens,
) -> tuple[Stage2Dataset, dict, pd.DataFrame]:
    os.makedirs(os.path.dirname(args.mol_token_cache_path), exist_ok=True)

    data_path = args.data_path if str(args.data_path).strip() else stage2_ckpt["args"]["data_path"]
    df = pd.read_pickle(data_path)

    max_pairs = args.max_pairs if args.max_pairs is not None else stage2_ckpt["args"].get("max_pairs", None)
    if max_pairs is not None:
        df = df.iloc[: int(max_pairs)].reset_index(drop=True)

    selected_modalities = _resolve_selected_modalities(args, stage2_ckpt, df)
    spectra_list = _build_multispectra_list(df, selected_modalities)

    need_rebuild = args.force_rebuild_mol_tokens

    if os.path.exists(args.mol_token_cache_path) and not need_rebuild:
        token_payload = torch.load(args.mol_token_cache_path, map_location="cpu")
        cached_equiv = int(token_payload.get("cache_settings", {}).get("num_equiv_smiles", 1))
        if cached_equiv < args.num_equiv_smiles:
            need_rebuild = True
        else:
            mol_token_variants = token_payload.get("mol_token_variants", None)
            if mol_token_variants is None:
                legacy_tokens = token_payload["mol_tokens"]
                mol_token_variants = [[t] for t in legacy_tokens]
            elif args.num_equiv_smiles < cached_equiv:
                keep_n = max(1, int(args.num_equiv_smiles))
                mol_token_variants = [variants[:keep_n] for variants in mol_token_variants]

            # If current run uses max_pairs smaller than cache size, keep the prefix only.
            if len(mol_token_variants) > len(df):
                mol_token_variants = mol_token_variants[: len(df)]
    else:
        need_rebuild = True

    if need_rebuild:
        mol_token_variants = []
        smiles_list = df[args.smiles_col].tolist()

        iterator = tqdm(smiles_list, total=len(smiles_list), desc="extract_mol_tokens", leave=False)
        for i, smiles in enumerate(iterator):
            smiles_variants = generate_equivalent_smiles(
                smiles,
                max_count=max(1, int(args.num_equiv_smiles)),
                seed=int(seed + i),
            )

            one_sample_variants = []
            for one_smiles in smiles_variants:
                idx = encode_mol_tokens(mol_model, one_smiles, device)
                tgt = torch.cat(
                    [
                        idx.long() + special.offset,
                        torch.tensor([special.eos_id], dtype=torch.long),
                    ]
                )
                one_sample_variants.append(tgt)

            mol_token_variants.append(one_sample_variants)

        torch.save(
            {
                "mol_token_variants": mol_token_variants,
                "cache_settings": {
                    "num_equiv_smiles": int(args.num_equiv_smiles),
                    "augment_seed": int(seed),
                },
            },
            args.mol_token_cache_path,
        )

    if len(mol_token_variants) < len(df):
        raise ValueError(
            "Cached mol token variants are fewer than requested samples. "
            "Please rerun with --force_rebuild_mol_tokens or reduce --max_pairs. "
            f"cache_len={len(mol_token_variants)}, data_len={len(df)}"
        )
    if len(mol_token_variants) > len(df):
        mol_token_variants = mol_token_variants[: len(df)]

    mean = np.asarray(stage2_ckpt["meta"]["spec_mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(stage2_ckpt["meta"]["spec_std"], dtype=np.float32).reshape(-1)
    spectra_preprocess = str(stage2_ckpt["meta"]["spectra_preprocess"])

    dataset = Stage2Dataset(
        spectra_list=spectra_list,
        mol_token_variants=mol_token_variants,
        mean=mean,
        std=std,
        spectra_preprocess=spectra_preprocess,
        augment_seed=int(seed),
        spectra_point_perturb_ratio=args.spectra_point_perturb_ratio,
    )

    meta = {
        "num_samples": len(dataset),
        "input_length": int(spectra_list[0].shape[1]),
        "num_modalities": int(spectra_list[0].shape[0]),
        "spectra_modalities": selected_modalities,
        "spectra_preprocess": spectra_preprocess,
        "spec_mean": mean.tolist(),
        "spec_std": std.tolist(),
        "mol_codebook_size": int(mol_model.vq.codebook_size),
        "max_mol_token_len": int(max(len(x[0]) for x in mol_token_variants)),
        "num_equiv_smiles": int(args.num_equiv_smiles),
    }
    return dataset, meta, df


def compute_token_accuracy(pred_ids: torch.Tensor, tgt_ids: torch.Tensor, tgt_mask: torch.Tensor) -> float:
    token_correct = ((pred_ids == tgt_ids) & tgt_mask).sum().item()
    token_total = tgt_mask.sum().item()
    token_acc = float(token_correct / token_total) if token_total > 0 else 0.0
    return token_acc


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def compute_label_smoothed_loss(logits: torch.Tensor, labels: torch.Tensor, smoothing: float) -> torch.Tensor:
    smooth = float(min(max(smoothing, 0.0), 0.999))
    log_probs = F.log_softmax(logits, dim=-1)

    valid = labels.ne(-100)
    if not torch.any(valid):
        return logits.new_tensor(0.0)

    safe_labels = labels.masked_fill(~valid, 0)
    nll = -log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    smooth_loss = -log_probs.mean(dim=-1)

    loss = (1.0 - smooth) * nll + smooth * smooth_loss
    return loss[valid].mean()


def evaluate_stage3_translation(
    model: SpecToMolStage3Translator,
    loader: DataLoader,
    device: torch.device,
    label_smoothing: float,
    desc: str,
) -> dict[str, float]:
    loss_total = 0.0
    tok_total = 0.0

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False)
        for batch in pbar:
            spectra = batch["spectra"].to(device)
            labels = batch["labels"].to(device)
            tgt_ids = batch["target_ids"].to(device)
            tgt_mask = batch["target_mask"].to(device)

            _, logits = model(spectra=spectra, labels=labels)
            ce_loss = compute_label_smoothed_loss(logits, labels, smoothing=label_smoothing)

            pred_ids = torch.argmax(logits, dim=-1)
            tok_acc = compute_token_accuracy(pred_ids, tgt_ids, tgt_mask)

            loss_total += float(ce_loss.item())
            tok_total += tok_acc

            pbar.set_postfix(
                ce=f"{ce_loss.item():.4f}",
                tok_acc=f"{tok_acc:.4f}",
            )

    steps = max(len(loader), 1)
    return {
        "ce_loss": loss_total / steps,
        "token_acc": tok_total / steps,
    }


def align_generated_to_target(generated: torch.Tensor, target_len: int, decoder_start_id: int, pad_id: int) -> torch.Tensor:
    if generated.shape[1] > 0 and torch.all(generated[:, 0] == decoder_start_id):
        generated = generated[:, 1:]

    if generated.shape[1] < target_len:
        pad_len = target_len - generated.shape[1]
        pad = torch.full((generated.shape[0], pad_len), pad_id, device=generated.device, dtype=generated.dtype)
        generated = torch.cat([generated, pad], dim=1)
    else:
        generated = generated[:, :target_len]

    return generated


def tokens_to_code_ids(tokens: list[int], special: TranslatorSpecialTokens, codebook_size: int, max_nodes: int) -> list[int]:
    out: list[int] = []
    for tok in tokens:
        if tok == special.eos_id:
            break
        if tok < special.offset:
            continue
        cid = tok - special.offset
        if 0 <= cid < codebook_size:
            out.append(cid)
        if len(out) >= max_nodes:
            break
    return out


def decode_codes_to_smiles(model: MolGraphVQVAE, code_ids: list[int], device: torch.device) -> str | None:
    if len(code_ids) == 0:
        return None

    idx = torch.tensor(code_ids, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        z_q = model.vq.get_codes_from_indices(idx)

        n_nodes = z_q.shape[1]
        atom_mask = torch.ones(1, n_nodes, dtype=torch.bool, device=device)

        pos_ids = torch.arange(n_nodes, device=device).unsqueeze(0)
        dec = z_q + model.position(pos_ids)
        dec, _ = model.decoder_gru(dec)

        full_adj_mask = torch.ones(1, n_nodes, n_nodes, dtype=torch.bool, device=device)
        eye = torch.eye(n_nodes, dtype=torch.bool, device=device).unsqueeze(0)
        full_adj_mask = full_adj_mask & (~eye)

        for block in model.decoder_blocks:
            dec = block(dec, node_mask=atom_mask, adj_mask=full_adj_mask, edge_emb=None)

        dec = model.decoder_norm(dec)
        atom_logits = model.atom_head(dec)

        hi = dec.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        hj = dec.unsqueeze(1).expand(-1, n_nodes, -1, -1)
        bond_logits = model.bond_head(torch.cat([hi, hj], dim=-1))
        bond_logits = 0.5 * (bond_logits + bond_logits.transpose(1, 2))

        atom_pred = torch.argmax(atom_logits, dim=-1).squeeze(0).cpu().tolist()
        bond_pred = torch.argmax(bond_logits, dim=-1).squeeze(0).cpu().tolist()

    from ogb.utils.features import allowable_features

    atom_vocab = allowable_features["possible_atomic_num_list"]
    bond_vocab = allowable_features["possible_bond_type_list"]

    rw = Chem.RWMol()

    try:
        for atom_type in atom_pred:
            atomic_num = int(atom_vocab[atom_type])
            if atomic_num <= 0:
                return None
            rw.AddAtom(Chem.Atom(atomic_num))

        for i in range(len(atom_pred)):
            for j in range(i + 1, len(atom_pred)):
                bt = int(bond_pred[i][j])
                if bt <= 0:
                    continue

                raw_idx = bt - 1
                if raw_idx < 0 or raw_idx >= len(bond_vocab):
                    continue

                bond_name = str(bond_vocab[raw_idx])
                if bond_name not in BOND_TYPE_MAP:
                    continue

                rw.AddBond(i, j, BOND_TYPE_MAP[bond_name])

        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def evaluate_stage3_score(
    model: SpecToMolStage3Translator,
    mol_model: MolGraphVQVAE,
    val_loader: DataLoader,
    target_smiles: list[str | None],
    special: TranslatorSpecialTokens,
    num_beams: int,
    max_eval_samples: int | None,
    device: torch.device,
) -> dict[str, float]:
    codebook_size = int(mol_model.vq.codebook_size)
    total = 0
    exact = 0
    valid = 0
    ptr = 0

    with torch.no_grad():
        for batch in val_loader:
            spectra = batch["spectra"].to(device)
            target_len = batch["target_ids"].shape[1]

            generated = model.generate(spectra=spectra, max_length=target_len + 1, num_beams=num_beams)
            generated = align_generated_to_target(
                generated,
                target_len=target_len,
                decoder_start_id=model.translator.config.decoder_start_token_id,
                pad_id=special.pad_id,
            )

            for row in generated.cpu().tolist():
                if max_eval_samples is not None and total >= max_eval_samples:
                    return {
                        "canonical_exact_acc": float(exact / max(total, 1)),
                        "valid_molecule_rate": float(valid / max(total, 1)),
                        "canonical_exact_acc_on_valid": float(exact / max(valid, 1)),
                        "samples": float(total),
                    }

                code_ids = tokens_to_code_ids(
                    row,
                    special,
                    codebook_size=codebook_size,
                    max_nodes=mol_model.max_num_nodes,
                )
                pred = decode_codes_to_smiles(mol_model, code_ids, device)
                tgt = target_smiles[ptr]
                ptr += 1

                total += 1
                if pred is not None:
                    valid += 1
                if pred is not None and tgt is not None and pred == tgt:
                    exact += 1

    return {
        "canonical_exact_acc": float(exact / max(total, 1)),
        "valid_molecule_rate": float(valid / max(total, 1)),
        "canonical_exact_acc_on_valid": float(exact / max(valid, 1)),
        "samples": float(total),
    }


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage2_model, stage2_ckpt = load_stage2_vqvae(args.stage2_ckpt, device)
    resolved_seed = int(args.seed if args.seed is not None else stage2_ckpt["args"].get("seed", 42))
    resolved_train_ratio = float(
        args.train_ratio if args.train_ratio is not None else stage2_ckpt["args"].get("train_ratio", 0.9)
    )
    resolved_val_ratio = float(
        args.val_ratio if args.val_ratio is not None else stage2_ckpt["args"].get("val_ratio", 0.05)
    )

    set_seed(resolved_seed)

    special = TranslatorSpecialTokens()
    mol_model, _ = load_mol_model(args.mol_ckpt, device)

    dataset, meta, df = build_or_load_stage3_data(
        args=args,
        stage2_ckpt=stage2_ckpt,
        mol_model=mol_model,
        device=device,
        seed=resolved_seed,
        special=special,
    )

    train_indices, val_indices, test_indices = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=resolved_train_ratio,
        val_ratio=resolved_val_ratio,
        seed=resolved_seed,
    )
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    val_target_smiles = [canonicalize_smiles(str(df.iloc[i][args.smiles_col])) for i in val_indices]
    test_target_smiles = [canonicalize_smiles(str(df.iloc[i][args.smiles_col])) for i in test_indices]

    collate = partial(stage2_collate_fn, pad_id=special.pad_id)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )

    vocab_size = special.offset + meta["mol_codebook_size"] + 1

    model = SpecToMolStage3Translator(
        spectra_vqvae=stage2_model,
        vocab_size=vocab_size,
        encoder_input_mode=args.encoder_input_mode,
        d_model=args.tl_d_model,
        d_ff=args.tl_d_ff,
        num_layers=args.tl_layers,
        num_heads=args.tl_heads,
        dropout=args.tl_dropout,
        cross_attn_temperature=args.cross_attn_temperature,
        special_tokens=special,
    ).to(device)

    model.set_stage2_trainable(args.finetune_stage2)

    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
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
            "seed": resolved_seed,
            "train_ratio": resolved_train_ratio,
            "val_ratio": resolved_val_ratio,
            "num_train_samples": len(train_indices),
            "num_val_samples": len(val_indices),
            "num_test_samples": len(test_indices),
            "translator_vocab_size": vocab_size,
            "special_tokens": special.__dict__,
            "stage2_ckpt": args.stage2_ckpt,
        },
    )

    global_step = 0
    best_stage3_score = -1.0
    early_stop_counter = 0

    for epoch in range(1, args.epochs + 1):
        dataset.set_epoch(epoch)
        dataset.set_randomized(True)
        model.train()
        if not args.finetune_stage2:
            model.spectra_vqvae.eval()

        train_ce_total = 0.0
        train_tok_total = 0.0

        train_pbar = tqdm(train_loader, desc=f"stage3-train {epoch}/{args.epochs}", leave=False)
        for it, batch in enumerate(train_pbar, start=1):
            spectra = batch["spectra"].to(device)
            labels = batch["labels"].to(device)
            tgt_ids = batch["target_ids"].to(device)
            tgt_mask = batch["target_mask"].to(device)

            _, logits = model(spectra=spectra, labels=labels)
            ce_loss = compute_label_smoothed_loss(logits, labels, smoothing=args.label_smoothing)

            optimizer.zero_grad(set_to_none=True)
            ce_loss.backward()
            optimizer.step()
            current_lr = scheduler.step(global_step + 1)

            with torch.no_grad():
                pred_ids = torch.argmax(logits, dim=-1)
                tok_acc = compute_token_accuracy(pred_ids, tgt_ids, tgt_mask)

            train_ce_total += float(ce_loss.item())
            train_tok_total += tok_acc

            train_pbar.set_postfix(
                ce=f"{ce_loss.item():.4f}",
                tok_acc=f"{tok_acc:.4f}",
            )

            if it % args.log_every == 0:
                swanlab.log(
                    {
                        "train/ce_loss_step": float(ce_loss.item()),
                        "train/token_acc_step": tok_acc,
                        "train/lr": current_lr,
                        "epoch": epoch,
                    },
                    step=global_step,
                )
            global_step += 1

        model.eval()
        dataset.set_randomized(False)

        val_metrics = evaluate_stage3_translation(
            model=model,
            loader=val_loader,
            device=device,
            label_smoothing=args.label_smoothing,
            desc=f"stage3-val {epoch}/{args.epochs}",
        )

        train_steps = max(len(train_loader), 1)
        train_ce = train_ce_total / train_steps
        train_tok = train_tok_total / train_steps

        swanlab.log(
            {
                "epoch": epoch,
                "train/ce_loss": train_ce,
                "train/token_acc": train_tok,
                "val/ce_loss": val_metrics["ce_loss"],
                "val/token_acc": val_metrics["token_acc"],
            },
            step=global_step,
        )

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "meta": {
                **meta,
                "translator_vocab_size": vocab_size,
                "special_tokens": special.__dict__,
                "stage2_ckpt": args.stage2_ckpt,
                "encoder_input_mode": args.encoder_input_mode,
                "cross_attn_temperature": float(args.cross_attn_temperature),
                "seed": resolved_seed,
                "train_ratio": resolved_train_ratio,
                "val_ratio": resolved_val_ratio,
            },
        }

        torch.save(ckpt, os.path.join(args.save_dir, "latest.pt"))

        print(
            f"[Epoch {epoch:03d}] train_ce={train_ce:.6f} train_tok_acc={train_tok:.4f} | "
            f"val_ce={val_metrics['ce_loss']:.6f} val_tok_acc={val_metrics['token_acc']:.4f}"
        )

        eval_every = max(1, int(args.stage3_eval_every))
        if epoch % eval_every == 0:
            stage3_metrics = evaluate_stage3_score(
                model=model,
                mol_model=mol_model,
                val_loader=val_loader,
                target_smiles=val_target_smiles,
                special=special,
                num_beams=args.num_beams,
                max_eval_samples=args.stage3_eval_max_samples,
                device=device,
            )
            stage3_score = float(stage3_metrics["canonical_exact_acc"])

            swanlab.log(
                {
                    "epoch": epoch,
                    "stage3/canonical_exact_acc": stage3_metrics["canonical_exact_acc"],
                    "stage3/valid_molecule_rate": stage3_metrics["valid_molecule_rate"],
                    "stage3/canonical_exact_acc_on_valid": stage3_metrics["canonical_exact_acc_on_valid"],
                    "stage3/samples": stage3_metrics["samples"],
                },
                step=global_step,
            )

            if stage3_score > (best_stage3_score + args.early_stop_min_delta):
                best_stage3_score = stage3_score
                early_stop_counter = 0
                torch.save(ckpt, os.path.join(args.save_dir, "best.pt"))
            else:
                early_stop_counter += 1

            print(
                f"[Stage3@Epoch {epoch:03d}] canonical_exact_acc={stage3_score:.6f} "
                f"valid_rate={stage3_metrics['valid_molecule_rate']:.6f} "
                f"patience_counter={early_stop_counter}"
            )

            if early_stop_counter >= max(1, int(args.early_stop_patience)):
                print(
                    f"Early stopping at epoch {epoch:03d}: "
                    f"stage3 canonical_exact_acc did not improve for {early_stop_counter} eval rounds "
                    f"(best={best_stage3_score:.6f})."
                )
                break

    dataset.set_randomized(False)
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

    test_translation_metrics = evaluate_stage3_translation(
        model=model,
        loader=test_loader,
        device=device,
        label_smoothing=args.label_smoothing,
        desc="stage3-test(best)",
    )

    test_stage3_metrics = evaluate_stage3_score(
        model=model,
        mol_model=mol_model,
        val_loader=test_loader,
        target_smiles=test_target_smiles,
        special=special,
        num_beams=args.num_beams,
        max_eval_samples=args.stage3_eval_max_samples,
        device=device,
    )

    swanlab.log(
        {
            "test/ce_loss": test_translation_metrics["ce_loss"],
            "test/token_acc": test_translation_metrics["token_acc"],
            "test/stage3_canonical_exact_acc": test_stage3_metrics["canonical_exact_acc"],
            "test/stage3_valid_molecule_rate": test_stage3_metrics["valid_molecule_rate"],
            "test/stage3_canonical_exact_acc_on_valid": test_stage3_metrics["canonical_exact_acc_on_valid"],
            "test/stage3_samples": test_stage3_metrics["samples"],
            "test/best_epoch": int(best_ckpt.get("epoch", -1)),
        },
        step=global_step,
    )

    print(
        f"[Test best@{int(best_ckpt.get('epoch', -1)):03d}] "
        f"test_ce={test_translation_metrics['ce_loss']:.6f} test_tok_acc={test_translation_metrics['token_acc']:.4f} | "
        f"stage3_exact={test_stage3_metrics['canonical_exact_acc']:.6f} "
        f"stage3_valid={test_stage3_metrics['valid_molecule_rate']:.6f}"
    )

    run.finish()


if __name__ == "__main__":
    main()
