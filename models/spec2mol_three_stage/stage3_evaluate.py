# Paper Section 3.5: Stage 3 inference and evaluation.
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.mol_vqvae.model import MolGraphVQVAE
from models.spec2mol_three_stage.dataset import Stage2Dataset, stage2_collate_fn
from models.spec2mol_three_stage.model import (
    SpecToMolStage3Translator,
    SpecToMolTranslator,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage3 evaluation: spectra -> mol tokens -> mol decoder -> canonical SMILES")
    parser.add_argument("--stage2_ckpt", type=str, default="./models/spec2mol_three_stage/checkpoints_stage2/best.pt")
    parser.add_argument(
        "--stage3_ckpt",
        type=str,
        default="./models/spec2mol_three_stage/checkpoints_stage3/best.pt",
    )
    parser.add_argument("--mol_ckpt", type=str, default="./models/mol_vqvae/checkpoints/best.pt")
    parser.add_argument("--data_path", type=str, default="./data/qm9s_data_df_all_spectra_smiles.pkl")
    parser.add_argument("--spectra_col", type=str, default="ir")
    parser.add_argument(
        "--spectra_modalities",
        type=str,
        default="",
        help="Comma-separated modalities to use, e.g. ir or ir,uv,raman. Empty means infer from ckpt.",
    )
    parser.add_argument("--smiles_col", type=str, default="smiles")
    parser.add_argument("--mol_token_cache_path", type=str, default="./data/cache/stage2_mol_token_new.pt")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mol_decode_batch_size", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=8)
    parser.add_argument(
        "--decode_strategy",
        choices=("beam", "sampling", "hybrid", "beam_sampling"),
        default="beam",
    )
    parser.add_argument("--sampling_temperature", type=float, default=0.8)
    parser.add_argument("--sampling_top_p", type=float, default=0.9)
    parser.add_argument("--sampling_top_k", type=int, default=50)
    parser.add_argument("--decode_seed", type=int, default=42)
    parser.add_argument("--eval_start", type=int, default=0)
    parser.add_argument("--max_eval", type=int, default=None)
    parser.add_argument(
        "--topk_values",
        type=str,
        default="1,3,5,10",
        help="Comma-separated k values for top-k(valid) accuracy, e.g. 1,3,5,10.",
    )
    parser.add_argument(
        "--initial_num_return_sequences",
        type=int,
        default=8,
        help="Initial number of generated candidates per sample for valid-topk evaluation.",
    )
    parser.add_argument(
        "--max_num_return_sequences",
        type=int,
        default=4096, # 32
        help="Maximum number of generated candidates per sample.",
    )
    parser.add_argument(
        "--num_return_growth_factor",
        type=float,
        default=4,
        help="Growth factor when valid candidates are insufficient.",
    )
    parser.add_argument(
        "--num_return_growth_step",
        type=int,
        default=16,
        help="Minimum additive growth of candidate count per expansion.",
    )
    parser.add_argument(
        "--stop_on_correct_hit",
        dest="stop_on_correct_hit",
        action="store_true",
        help="Stop candidate expansion once the correct molecule is found among valid unique candidates.",
    )
    parser.add_argument(
        "--no_stop_on_correct_hit",
        dest="stop_on_correct_hit",
        action="store_false",
        help="Disable early stop even if the correct molecule is found.",
    )
    parser.set_defaults(stop_on_correct_hit=True)
    return parser.parse_args()


def parse_topk_values(value: str) -> list[int]:
    raw = [x.strip() for x in str(value).split(",") if x.strip()]
    if not raw:
        raise ValueError("--topk_values is empty.")

    vals: list[int] = []
    for one in raw:
        k = int(one)
        if k <= 0:
            raise ValueError(f"top-k value must be positive, got {k}")
        vals.append(k)

    return sorted(set(vals))


def next_num_return_sequences(current: int, max_count: int, growth_factor: float, growth_step: int) -> int:
    if current >= max_count:
        return max_count

    safe_factor = max(float(growth_factor), 1.01)
    factor_next = int(np.ceil(current * safe_factor))
    step_next = current + max(int(growth_step), 1)
    nxt = max(current + 1, factor_next, step_next)
    return min(nxt, max_count)


def parse_modalities_arg(value: str) -> list[str]:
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


def resolve_spectra_modalities(args: argparse.Namespace, ckpt: dict, df: pd.DataFrame) -> list[str]:
    if str(args.spectra_modalities).strip():
        selected = parse_modalities_arg(args.spectra_modalities)
    elif "spectra_modalities" in ckpt.get("meta", {}):
        selected = [str(x).strip().lower() for x in ckpt["meta"]["spectra_modalities"]]
    else:
        fallback = str(ckpt.get("args", {}).get("spectra_col", args.spectra_col)).strip().lower()
        selected = parse_modalities_arg(fallback)

    missing = [m for m in selected if m not in df.columns]
    if missing:
        raise KeyError(f"Missing spectra columns in data file: {missing}")

    expected_modalities = int(ckpt.get("meta", {}).get("num_modalities", len(selected)))
    if expected_modalities != len(selected):
        raise ValueError(
            f"Selected modalities count ({len(selected)}) does not match checkpoint num_modalities ({expected_modalities})."
        )

    return selected


def build_multispectra_list(df: pd.DataFrame, modalities: list[str]) -> list[np.ndarray]:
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


def canonicalize_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)

def canonicalize_smiles_without_chirality(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def load_mol_model(path: str, device: torch.device) -> MolGraphVQVAE:
    ckpt = torch.load(path, map_location="cpu")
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
    return model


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


def load_stage3_model(
    stage3_path: str,
    stage2_path: str,
    device: torch.device,
) -> tuple[SpecToMolStage3Translator, dict, dict, TranslatorSpecialTokens]:
    stage3_ckpt = torch.load(stage3_path, map_location="cpu")
    stage2_model, stage2_ckpt = load_stage2_vqvae(stage2_path, device)

    args = stage3_ckpt["args"]
    meta = stage3_ckpt["meta"]

    special_cfg = meta.get("special_tokens", None)
    if special_cfg is None:
        special = TranslatorSpecialTokens()
    else:
        special = TranslatorSpecialTokens(
            pad_id=int(special_cfg["pad_id"]),
            eos_id=int(special_cfg["eos_id"]),
            offset=int(special_cfg["offset"]),
        )

    enc_pos_rows = int(stage3_ckpt["model"]["translator.model.encoder.embed_positions.weight"].shape[0])
    max_position_embeddings = max(enc_pos_rows - 2, 8)

    model = SpecToMolStage3Translator(
        spectra_vqvae=stage2_model,
        vocab_size=int(meta["translator_vocab_size"]),
        encoder_input_mode=str(meta.get("encoder_input_mode", args.get("encoder_input_mode", "vq_proj"))),
        d_model=int(args["tl_d_model"]),
        d_ff=int(args["tl_d_ff"]),
        num_layers=int(args["tl_layers"]),
        num_heads=int(args["tl_heads"]),
        dropout=float(args["tl_dropout"]),
        cross_attn_temperature=float(meta.get("cross_attn_temperature", args.get("cross_attn_temperature", 1.0))),
        max_position_embeddings=max_position_embeddings,
        special_tokens=special,
    )

    model.load_state_dict(stage3_ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    return model, stage3_ckpt, stage2_ckpt, special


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


def predictions_to_smiles(atom_pred: list[int], bond_pred: list[list[int]]) -> str | None:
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

    return predictions_to_smiles(atom_pred, bond_pred)


def decode_codes_to_smiles_batch(
    model: MolGraphVQVAE,
    code_id_lists: list[list[int]],
    device: torch.device,
    batch_size: int = 256,
) -> list[str | None]:
    outputs: list[str | None] = [None] * len(code_id_lists)
    nonempty = [(position, codes) for position, codes in enumerate(code_id_lists) if codes]
    safe_batch_size = max(int(batch_size), 1)

    for chunk_start in range(0, len(nonempty), safe_batch_size):
        chunk = nonempty[chunk_start : chunk_start + safe_batch_size]
        lengths = [len(codes) for _, codes in chunk]
        max_nodes = max(lengths)

        indices_cpu = torch.zeros((len(chunk), max_nodes), dtype=torch.long)
        for row, (_, codes) in enumerate(chunk):
            indices_cpu[row, : len(codes)] = torch.tensor(codes, dtype=torch.long)
        indices = indices_cpu.to(device)
        lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
        atom_mask = torch.arange(max_nodes, device=device).unsqueeze(0) < lengths_tensor.unsqueeze(1)

        with torch.no_grad():
            z_q = model.vq.get_codes_from_indices(indices)
            pos_ids = torch.arange(max_nodes, device=device).unsqueeze(0).expand(len(chunk), -1)
            dec = z_q + model.position(pos_ids)
            dec = dec.masked_fill(~atom_mask.unsqueeze(-1), 0.0)
            dec, _ = model.decoder_gru(dec)

            full_adj_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)
            eye = torch.eye(max_nodes, dtype=torch.bool, device=device).unsqueeze(0)
            full_adj_mask = full_adj_mask & (~eye)

            for block in model.decoder_blocks:
                dec = block(dec, node_mask=atom_mask, adj_mask=full_adj_mask, edge_emb=None)

            dec = model.decoder_norm(dec)
            atom_pred = torch.argmax(model.atom_head(dec), dim=-1)

            hi = dec.unsqueeze(2).expand(-1, -1, max_nodes, -1)
            hj = dec.unsqueeze(1).expand(-1, max_nodes, -1, -1)
            bond_logits = model.bond_head(torch.cat([hi, hj], dim=-1))
            bond_logits = 0.5 * (bond_logits + bond_logits.transpose(1, 2))
            bond_pred = torch.argmax(bond_logits, dim=-1)

            atom_pred = atom_pred.cpu()
            bond_pred = bond_pred.cpu()

        for row, ((output_position, _), num_nodes) in enumerate(zip(chunk, lengths)):
            outputs[output_position] = predictions_to_smiles(
                atom_pred[row, :num_nodes].tolist(),
                bond_pred[row, :num_nodes, :num_nodes].tolist(),
            )

    return outputs


def generate_valid_smiles_candidates(
    model: SpecToMolStage3Translator | SpecToMolTranslator,
    mol_model: MolGraphVQVAE,
    spectra_one: torch.Tensor,
    target_len: int,
    target_smiles: str | None,
    special: TranslatorSpecialTokens,
    num_beams: int,
    decode_strategy: str,
    sampling_temperature: float,
    sampling_top_p: float,
    sampling_top_k: int,
    need_valid_count: int,
    initial_num_return_sequences: int,
    max_num_return_sequences: int,
    num_return_growth_factor: float,
    num_return_growth_step: int,
    stop_on_correct_hit: bool,
    device: torch.device,
    decoded_smiles_cache: dict[tuple[int, ...], str | None] | None = None,
    mol_decode_batch_size: int = 256,
) -> tuple[str | None, list[str], int]:
    max_num_return_sequences = max(int(max_num_return_sequences), 1)
    num_return_sequences = min(
        max_num_return_sequences,
        max(int(initial_num_return_sequences), int(need_valid_count), 1),
    )

    codebook_size = int(mol_model.vq.codebook_size)
    top1_pred: str | None = None
    unique_valid_preds: list[str] = []
    seen_valid_smiles: set[str] = set()
    if decoded_smiles_cache is None:
        decoded_smiles_cache = {}
    encoder_hidden_states, encoder_attention_mask = model.encode_spectra(spectra_one)

    while True:
        if decode_strategy == "beam":
            effective_num_beams = max(int(num_beams), int(num_return_sequences))
        elif decode_strategy == "beam_sampling":
            effective_num_beams = int(num_beams)
        elif decode_strategy in ("sampling", "hybrid"):
            effective_num_beams = 1
        else:
            raise ValueError(f"Unsupported decode_strategy={decode_strategy!r}")

        generated = model.generate_from_encoder(
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
            max_length=target_len + 1,
            num_beams=effective_num_beams,
            num_return_sequences=num_return_sequences,
            decode_strategy=decode_strategy,
            sampling_temperature=sampling_temperature,
            sampling_top_p=sampling_top_p,
            sampling_top_k=sampling_top_k,
        )
        generated = align_generated_to_target(
            generated,
            target_len=target_len,
            decoder_start_id=model.translator.config.decoder_start_token_id,
            pad_id=special.pad_id,
        )

        rows = generated.cpu().tolist()
        row_code_keys: list[tuple[int, ...]] = []
        uncached_code_ids: dict[tuple[int, ...], list[int]] = {}
        for row in rows:
            code_ids = tokens_to_code_ids(
                row,
                special,
                codebook_size=codebook_size,
                max_nodes=mol_model.max_num_nodes,
            )
            code_key = tuple(code_ids)
            row_code_keys.append(code_key)
            if code_key not in decoded_smiles_cache and code_key not in uncached_code_ids:
                uncached_code_ids[code_key] = code_ids

        if uncached_code_ids:
            uncached_keys = list(uncached_code_ids)
            decoded_preds = decode_codes_to_smiles_batch(
                mol_model,
                [uncached_code_ids[key] for key in uncached_keys],
                device,
                batch_size=mol_decode_batch_size,
            )
            decoded_smiles_cache.update(zip(uncached_keys, decoded_preds))

        one_round_all_preds: list[str | None] = []

        for code_key in row_code_keys:
            pred = decoded_smiles_cache[code_key]
            one_round_all_preds.append(pred)
            if pred is not None and pred not in seen_valid_smiles:
                seen_valid_smiles.add(pred)
                unique_valid_preds.append(pred)

        if top1_pred is None:
            top1_pred = one_round_all_preds[0] if one_round_all_preds else None

        hit_correct = bool(target_smiles is not None and target_smiles in seen_valid_smiles)
        if stop_on_correct_hit and hit_correct:
            break

        if len(unique_valid_preds) >= need_valid_count or num_return_sequences >= max_num_return_sequences:
            break

        next_count = next_num_return_sequences(
            current=num_return_sequences,
            max_count=max_num_return_sequences,
            growth_factor=num_return_growth_factor,
            growth_step=num_return_growth_step,
        )
        if next_count <= num_return_sequences:
            break
        num_return_sequences = next_count

    return top1_pred, unique_valid_preds, num_return_sequences


def main() -> None:
    args = parse_args()
    if args.sampling_temperature <= 0.0:
        raise ValueError(f"--sampling_temperature must be > 0, got {args.sampling_temperature}")
    if not 0.0 < args.sampling_top_p <= 1.0:
        raise ValueError(f"--sampling_top_p must be in (0, 1], got {args.sampling_top_p}")
    if args.sampling_top_k < 0:
        raise ValueError(f"--sampling_top_k must be >= 0, got {args.sampling_top_k}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, stage3_ckpt, stage2_ckpt, special = load_stage3_model(args.stage3_ckpt, args.stage2_ckpt, device)
    source_ckpt = stage3_ckpt
    train_ratio = float(stage3_ckpt["meta"].get("train_ratio", stage2_ckpt["args"].get("train_ratio", 0.9)))
    val_ratio = float(stage3_ckpt["meta"].get("val_ratio", stage2_ckpt["args"].get("val_ratio", 0.05)))
    seed = int(stage3_ckpt["meta"].get("seed", stage2_ckpt["args"].get("seed", 42)))
    token_cache_path = stage3_ckpt["args"].get("mol_token_cache_path", args.mol_token_cache_path)
    data_path = stage3_ckpt["args"].get("data_path", "")
    if not str(data_path).strip():
        data_path = stage2_ckpt["args"].get("data_path", args.data_path)

    mol_model = load_mol_model(args.mol_ckpt, device)

    payload = torch.load(token_cache_path, map_location="cpu")
    mol_token_variants = payload.get("mol_token_variants", None)
    if mol_token_variants is None:
        legacy_tokens = payload["mol_tokens"]
        mol_token_variants = [[t] for t in legacy_tokens]

    df = pd.read_pickle(data_path)
    max_pairs = source_ckpt["args"].get("max_pairs", None)
    if max_pairs is not None:
        df = df.iloc[: int(max_pairs)].reset_index(drop=True)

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

    _, _, test_indices = deterministic_train_val_test_indices(
        len(dataset),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    if args.eval_start < 0:
        raise ValueError(f"--eval_start must be non-negative, got {args.eval_start}")
    test_indices = test_indices[args.eval_start :]
    if args.max_eval is not None:
        test_indices = test_indices[: args.max_eval]

    subset = Subset(dataset, test_indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda b: stage2_collate_fn(b, pad_id=special.pad_id),
    )

    # target_smiles = [canonicalize_smiles(str(df.iloc[i][args.smiles_col])) for i in test_indices]
    target_smiles = [canonicalize_smiles_without_chirality(str(df.iloc[i][args.smiles_col])) for i in test_indices]

    topk_values = parse_topk_values(args.topk_values)
    max_topk = max(topk_values)
    total = 0
    exact = 0
    valid = 0
    topk_hits = {k: 0 for k in topk_values}
    topk_reached = {k: 0 for k in topk_values}
    sum_valid_candidates = 0
    sum_generated_candidates = 0
    ptr = 0
    decoded_smiles_cache: dict[tuple[int, ...], str | None] = {}

    torch.manual_seed(int(args.decode_seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.decode_seed))

    with torch.no_grad():
        pbar = tqdm(loader, desc="stage3-test-eval", leave=False)
        for batch in pbar:
            spectra = batch["spectra"].to(device)
            target_len = batch["target_ids"].shape[1]

            for i in range(spectra.shape[0]):
                one_spectra = spectra[i : i + 1]
                tgt = target_smiles[ptr]
                pred, valid_preds, used_candidates = generate_valid_smiles_candidates(
                    model=model,
                    mol_model=mol_model,
                    spectra_one=one_spectra,
                    target_len=target_len,
                    target_smiles=tgt,
                    special=special,
                    num_beams=args.num_beams,
                    decode_strategy=args.decode_strategy,
                    sampling_temperature=args.sampling_temperature,
                    sampling_top_p=args.sampling_top_p,
                    sampling_top_k=args.sampling_top_k,
                    need_valid_count=max_topk,
                    initial_num_return_sequences=args.initial_num_return_sequences,
                    max_num_return_sequences=args.max_num_return_sequences,
                    num_return_growth_factor=args.num_return_growth_factor,
                    num_return_growth_step=args.num_return_growth_step,
                    stop_on_correct_hit=args.stop_on_correct_hit,
                    device=device,
                    decoded_smiles_cache=decoded_smiles_cache,
                    mol_decode_batch_size=args.mol_decode_batch_size,
                )

                ptr += 1

                total += 1
                sum_valid_candidates += len(valid_preds)
                sum_generated_candidates += used_candidates

                if pred is not None:
                    valid += 1
                if pred is not None and tgt is not None and pred == tgt:
                    exact += 1

                hit_rank: int | None = None
                if tgt is not None and tgt in valid_preds:
                    hit_rank = int(valid_preds.index(tgt) + 1)

                for k in topk_values:
                    reached_by_count = len(valid_preds) >= k
                    reached_by_hit = hit_rank is not None and hit_rank <= k
                    if reached_by_count or reached_by_hit:
                        topk_reached[k] += 1
                    if tgt is not None and tgt in valid_preds[:k]:
                        topk_hits[k] += 1

            postfix = {
                "top1": f"{exact/max(total,1):.4f}",
                f"top{max_topk}_valid": f"{topk_hits[max_topk]/max(total,1):.4f}",
                "valid@1": f"{valid/max(total,1):.4f}",
            }
            pbar.set_postfix(**postfix)

    print("=== Stage3 Spec->Mol Evaluation ===")
    print(f"samples: {total}")
    print(f"canonical_exact_acc: {exact / max(total, 1):.6f}")
    print(f"valid_molecule_rate: {valid / max(total, 1):.6f}")
    print(f"canonical_exact_acc_on_valid: {exact / max(valid, 1):.6f}")
    for k in topk_values:
        print(f"top{k}_valid_acc: {topk_hits[k] / max(total, 1):.6f}")
    for k in topk_values:
        print(f"top{k}_valid_reached_rate: {topk_reached[k] / max(total, 1):.6f}")
    print(f"avg_valid_candidates_per_sample: {sum_valid_candidates / max(total, 1):.6f}")
    print(f"avg_generated_candidates_per_sample: {sum_generated_candidates / max(total, 1):.6f}")
    print(f"max_num_return_sequences: {int(args.max_num_return_sequences)}")
    print(f"stop_on_correct_hit: {bool(args.stop_on_correct_hit)}")
    print(f"mode: legacy-stage2-monolithic ({args.stage2_ckpt})")
    print(f"raw_total: {total}")
    print(f"raw_exact: {exact}")
    print(f"raw_valid: {valid}")
    for k in topk_values:
        print(f"raw_top{k}_hits: {topk_hits[k]}")
    for k in topk_values:
        print(f"raw_top{k}_reached: {topk_reached[k]}")
    print(f"raw_sum_valid_candidates: {sum_valid_candidates}")
    print(f"raw_sum_generated_candidates: {sum_generated_candidates}")


if __name__ == "__main__":
    main()
