from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BartConfig, BartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

from models.vector_quantize_pytorch import VectorQuantize


@dataclass
class TranslatorSpecialTokens:
    pad_id: int = 0
    eos_id: int = 1
    offset: int = 2


class SpectraEncoder(nn.Module):
    def __init__(
        self,
        input_length: int,
        num_modalities: int = 1,
        patch_len: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_length = input_length
        self.num_modalities = int(num_modalities)
        if self.num_modalities <= 0:
            raise ValueError(f"num_modalities must be positive, got {self.num_modalities}")
        self.patch_len = patch_len
        self.padded_length = ((input_length + patch_len - 1) // patch_len) * patch_len
        self.num_patches = self.padded_length // patch_len

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(1, self.num_modalities, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def _ensure_multivariate(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.dim() != 3:
            raise ValueError(f"Expected spectra tensor with shape [B, C, L] or [B, L], got {tuple(x.shape)}")
        if x.shape[1] != self.num_modalities:
            raise ValueError(
                f"Input modality count mismatch: expected {self.num_modalities}, got {int(x.shape[1])}."
            )
        return x

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] < self.padded_length:
            x = F.pad(x, (0, self.padded_length - x.shape[-1]))
        return x.unfold(dimension=-1, size=self.patch_len, step=self.patch_len)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self._ensure_multivariate(x)
        patches = self._patchify(x)
        h = self.patch_proj(patches)
        h = h + self.pos_embed.unsqueeze(1)
        h = h + self.modality_embed[:, : h.shape[1], :].unsqueeze(2)
        h = h.reshape(h.shape[0], h.shape[1] * h.shape[2], h.shape[3])
        h = self.encoder(h)
        h = self.norm(h)

        attn_mask = torch.ones(h.shape[:2], dtype=torch.long, device=h.device)
        return h, attn_mask


class SpectraDecoder(nn.Module):
    def __init__(
        self,
        output_length: int,
        num_modalities: int = 1,
        patch_len: int = 64,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.output_length = output_length
        self.num_modalities = int(num_modalities)
        if self.num_modalities <= 0:
            raise ValueError(f"num_modalities must be positive, got {self.num_modalities}")
        self.patch_len = patch_len
        self.padded_length = ((output_length + patch_len - 1) // patch_len) * patch_len
        self.num_patches = self.padded_length // patch_len

        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.modality_embed = nn.Parameter(torch.randn(1, self.num_modalities, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.patch_out = nn.Linear(d_model, patch_len)

    def forward(self, enc_hidden: torch.Tensor) -> torch.Tensor:
        expected_tokens = self.num_modalities * self.num_patches
        if enc_hidden.dim() != 3 or enc_hidden.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected encoded tokens with shape [B, {expected_tokens}, D], got {tuple(enc_hidden.shape)}"
            )

        h = enc_hidden.reshape(enc_hidden.shape[0], self.num_modalities, self.num_patches, enc_hidden.shape[-1])
        h = h + self.pos_embed.unsqueeze(1)
        h = h + self.modality_embed[:, : h.shape[1], :].unsqueeze(2)
        h = h.reshape(h.shape[0], expected_tokens, h.shape[-1])
        h = self.decoder(h)
        h = self.norm(h)

        h = h.reshape(h.shape[0], self.num_modalities, self.num_patches, h.shape[-1])
        patches = self.patch_out(h)
        spectra = patches.reshape(patches.shape[0], self.num_modalities, self.padded_length)
        return spectra[:, :, : self.output_length]


class SpectraVQVAE(nn.Module):
    def __init__(
        self,
        spectra_encoder: SpectraEncoder,
        spectra_decoder: SpectraDecoder,
        d_model: int,
        vq_codebook_size: int = 512,
        vq_codebook_dim: int | None = None,
        vq_commitment_weight: float = 1.0,
        vq_decay: float = 0.99,
        rq_num_quantizers: int = 1,
    ) -> None:
        super().__init__()
        self.spectra_encoder = spectra_encoder
        self.spectra_decoder = spectra_decoder

        self.rq_num_quantizers = int(rq_num_quantizers)
        if self.rq_num_quantizers <= 0:
            raise ValueError(f"rq_num_quantizers must be >= 1, got {self.rq_num_quantizers}")

        vq_layers = []
        for _ in range(self.rq_num_quantizers):
            vq_layers.append(
                VectorQuantize(
                    dim=d_model,
                    codebook_size=vq_codebook_size,
                    codebook_dim=vq_codebook_dim,
                    commitment_weight=vq_commitment_weight,
                    decay=vq_decay,
                    kmeans_init=True,
                    kmeans_iters=10,
                    threshold_ema_dead_code=0,
                    channel_last=True,
                )
            )
        self.spec_vq_layers = nn.ModuleList(vq_layers)
        # Keep alias for compatibility with code that expects a single codebook module.
        self.spec_vq = self.spec_vq_layers[0]

    @property
    def codebook_size(self) -> int:
        return int(self.spec_vq_layers[0].codebook_size)

    def encode(self, spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.spectra_encoder(spectra)

    def quantize(self, enc_hidden: torch.Tensor, enc_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = enc_mask.bool()
        if self.rq_num_quantizers == 1:
            return self.spec_vq_layers[0](enc_hidden, mask=mask)

        residual = enc_hidden
        quantized_sum = torch.zeros_like(enc_hidden)
        losses = []
        all_indices = []

        for vq in self.spec_vq_layers:
            z_q_i, idx_i, vq_loss_i = vq(residual, mask=mask)
            quantized_sum = quantized_sum + z_q_i
            residual = residual - z_q_i
            losses.append(vq_loss_i)
            all_indices.append(idx_i)

        indices = torch.stack(all_indices, dim=-1)
        vq_loss = torch.stack(losses).mean()
        return quantized_sum, indices, vq_loss

    def forward(
        self,
        spectra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_hidden, enc_mask = self.spectra_encoder(spectra)
        z_q, indices, vq_loss = self.quantize(enc_hidden, enc_mask)
        recon = self.spectra_decoder(z_q)
        return recon, vq_loss, indices, enc_mask, z_q

    def reconstruct(self, spectra: torch.Tensor) -> torch.Tensor:
        recon, _, _, _, _ = self.forward(spectra)
        return recon


class SpecToMolStage3Translator(nn.Module):
    def __init__(
        self,
        spectra_vqvae: SpectraVQVAE,
        vocab_size: int,
        encoder_input_mode: Literal["vq_proj", "vq_id_embedding"] = "vq_proj",
        d_model: int = 256,
        d_ff: int = 1024,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        cross_attn_temperature: float = 1.0,
        max_position_embeddings: int = 512,
        special_tokens: TranslatorSpecialTokens = TranslatorSpecialTokens(),
    ) -> None:
        super().__init__()
        if encoder_input_mode not in ("vq_proj", "vq_id_embedding"):
            raise ValueError(
                f"Unsupported encoder_input_mode={encoder_input_mode}. "
                "Choose from {'vq_proj', 'vq_id_embedding'}."
            )

        self.special_tokens = special_tokens
        self.spectra_vqvae = spectra_vqvae
        self.encoder_input_mode = str(encoder_input_mode)

        spec_dim = int(self.spectra_vqvae.spectra_encoder.norm.normalized_shape[0])
        if self.encoder_input_mode == "vq_proj":
            self.vq_projector = nn.Linear(spec_dim, d_model)
            self.vq_id_embedding = None
        else:
            self.vq_projector = None
            self.vq_id_embedding = nn.Embedding(self.spectra_vqvae.codebook_size, d_model)

        self.translator = BartForConditionalGeneration(
            BartConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                encoder_ffn_dim=d_ff,
                decoder_ffn_dim=d_ff,
                encoder_layers=num_layers,
                decoder_layers=num_layers,
                encoder_attention_heads=num_heads,
                decoder_attention_heads=num_heads,
                dropout=dropout,
                attention_dropout=dropout,
                activation_dropout=dropout,
                encoder_layerdrop=0.0,
                decoder_layerdrop=0.0,
                max_position_embeddings=max_position_embeddings,
                bos_token_id=special_tokens.eos_id,
                decoder_start_token_id=special_tokens.pad_id,
                pad_token_id=special_tokens.pad_id,
                eos_token_id=special_tokens.eos_id,
                forced_eos_token_id=special_tokens.eos_id,
            )
        )

        self._cross_attn_base_scalings = [
            float(layer.encoder_attn.scaling) for layer in self.translator.model.decoder.layers
        ]
        self.cross_attn_temperature = 1.0
        self.set_cross_attn_temperature(float(cross_attn_temperature))

    def set_cross_attn_temperature(self, temperature: float) -> None:
        temp = float(temperature)
        if temp <= 0.0:
            raise ValueError(f"cross_attn_temperature must be > 0, got {temp}")

        self.cross_attn_temperature = temp
        for layer, base_scaling in zip(self.translator.model.decoder.layers, self._cross_attn_base_scalings):
            layer.encoder_attn.scaling = float(base_scaling / temp)

    def set_stage2_trainable(self, trainable: bool) -> None:
        for p in self.spectra_vqvae.parameters():
            p.requires_grad = bool(trainable)

    def _build_encoder_inputs(self, spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc_hidden, enc_mask = self.spectra_vqvae.encode(spectra)
        z_q, indices, _ = self.spectra_vqvae.quantize(enc_hidden, enc_mask)

        if self.encoder_input_mode == "vq_proj":
            if self.vq_projector is None:
                raise RuntimeError("vq_projector is None under vq_proj mode")
            inputs_embeds = self.vq_projector(z_q)
        else:
            if self.vq_id_embedding is None:
                raise RuntimeError("vq_id_embedding is None under vq_id_embedding mode")
            if indices.dim() == 3:
                # Residual quantization stores codes as [B, T, Q] from coarse->fine.
                # Aggregate all quantizer embeddings to retain full code information.
                inputs_embeds = self.vq_id_embedding(indices).sum(dim=-2)
            else:
                inputs_embeds = self.vq_id_embedding(indices)

        return inputs_embeds, enc_mask

    def encode_spectra(self, spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs_embeds, enc_mask = self._build_encoder_inputs(spectra)
        enc_outputs = self.translator.model.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=enc_mask,
            return_dict=True,
        )
        return enc_outputs.last_hidden_state, enc_mask

    def forward(self, spectra: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoder_hidden_states, enc_mask = self.encode_spectra(spectra)

        out = self.translator(
            encoder_outputs=BaseModelOutput(last_hidden_state=encoder_hidden_states),
            attention_mask=enc_mask,
            labels=labels,
            return_dict=True,
        )
        return out.loss, out.logits

    def generate_from_encoder(
        self,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        max_length: int,
        num_beams: int = 5,
        num_return_sequences: int = 1,
        decode_strategy: Literal["beam", "sampling", "hybrid", "beam_sampling"] = "beam",
        sampling_temperature: float = 0.8,
        sampling_top_p: float = 0.9,
        sampling_top_k: int = 50,
    ) -> torch.Tensor:
        def fresh_encoder_outputs() -> BaseModelOutput:
            # Hugging Face generation expands encoder_outputs in place.
            return BaseModelOutput(last_hidden_state=encoder_hidden_states)

        if decode_strategy == "beam":
            return self.translator.generate(
                encoder_outputs=fresh_encoder_outputs(),
                attention_mask=attention_mask,
                max_length=max_length,
                num_beams=num_beams,
                num_return_sequences=num_return_sequences,
            )
        if decode_strategy not in ("sampling", "hybrid", "beam_sampling"):
            raise ValueError(f"Unsupported decode_strategy={decode_strategy!r}")
        if num_return_sequences < 1:
            raise ValueError(f"num_return_sequences must be >= 1, got {num_return_sequences}")
        if sampling_temperature <= 0.0:
            raise ValueError(f"sampling_temperature must be > 0, got {sampling_temperature}")
        if not 0.0 < sampling_top_p <= 1.0:
            raise ValueError(f"sampling_top_p must be in (0, 1], got {sampling_top_p}")
        if sampling_top_k < 0:
            raise ValueError(f"sampling_top_k must be >= 0, got {sampling_top_k}")

        if decode_strategy == "sampling":
            return self.translator.generate(
                encoder_outputs=fresh_encoder_outputs(),
                attention_mask=attention_mask,
                max_length=max_length,
                num_beams=1,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                temperature=float(sampling_temperature),
                top_p=float(sampling_top_p),
                top_k=int(sampling_top_k),
            )

        first_num_beams = 1 if decode_strategy == "hybrid" else int(num_beams)
        deterministic_first = self.translator.generate(
            encoder_outputs=fresh_encoder_outputs(),
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=first_num_beams,
            num_return_sequences=1,
            do_sample=False,
        )
        if num_return_sequences == 1:
            return deterministic_first

        sampled = self.translator.generate(
            encoder_outputs=fresh_encoder_outputs(),
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=1,
            num_return_sequences=num_return_sequences - 1,
            do_sample=True,
            temperature=float(sampling_temperature),
            top_p=float(sampling_top_p),
            top_k=int(sampling_top_k),
        )

        combined_length = max(deterministic_first.shape[1], sampled.shape[1])
        pad_id = int(self.translator.config.pad_token_id)
        if deterministic_first.shape[1] < combined_length:
            deterministic_first = F.pad(
                deterministic_first,
                (0, combined_length - deterministic_first.shape[1]),
                value=pad_id,
            )
        if sampled.shape[1] < combined_length:
            sampled = F.pad(sampled, (0, combined_length - sampled.shape[1]), value=pad_id)

        batch_size = encoder_hidden_states.shape[0]
        sampled = sampled.reshape(batch_size, num_return_sequences - 1, combined_length)
        combined = torch.cat([deterministic_first.unsqueeze(1), sampled], dim=1)
        return combined.reshape(batch_size * num_return_sequences, combined_length)

    def generate(
        self,
        spectra: torch.Tensor,
        max_length: int,
        num_beams: int = 5,
        num_return_sequences: int = 1,
        decode_strategy: Literal["beam", "sampling", "hybrid", "beam_sampling"] = "beam",
        sampling_temperature: float = 0.8,
        sampling_top_p: float = 0.9,
        sampling_top_k: int = 50,
    ) -> torch.Tensor:
        encoder_hidden_states, enc_mask = self.encode_spectra(spectra)
        return self.generate_from_encoder(
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=enc_mask,
            max_length=max_length,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
            decode_strategy=decode_strategy,
            sampling_temperature=sampling_temperature,
            sampling_top_p=sampling_top_p,
            sampling_top_k=sampling_top_k,
        )


class SpecToMolTranslator(nn.Module):
    def __init__(
        self,
        spectra_encoder: SpectraEncoder,
        vocab_size: int,
        d_model: int = 256,
        d_ff: int = 1024,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_position_embeddings: int = 512,
        vq_codebook_size: int = 512,
        vq_commitment_weight: float = 1.0,
        vq_decay: float = 0.99,
        translator_use_quantized_embedding: bool = False,
        spectra_decoder: SpectraDecoder | None = None,
        special_tokens: TranslatorSpecialTokens = TranslatorSpecialTokens(),
    ) -> None:
        super().__init__()
        self.special_tokens = special_tokens
        self.spectra_encoder = spectra_encoder
        self.spectra_decoder = spectra_decoder
        self.translator_use_quantized_embedding = bool(translator_use_quantized_embedding)

        self.spec_vq = VectorQuantize(
            dim=d_model,
            codebook_size=vq_codebook_size,
            commitment_weight=vq_commitment_weight,
            decay=vq_decay,
            kmeans_init=True,
            kmeans_iters=10,
            threshold_ema_dead_code=0,
            channel_last=True,
        )

        self.translator = BartForConditionalGeneration(
            BartConfig(
                vocab_size=vocab_size,
                d_model=d_model,
                encoder_ffn_dim=d_ff,
                decoder_ffn_dim=d_ff,
                encoder_layers=num_layers,
                decoder_layers=num_layers,
                encoder_attention_heads=num_heads,
                decoder_attention_heads=num_heads,
                dropout=dropout,
                attention_dropout=dropout,
                activation_dropout=dropout,
                encoder_layerdrop=0.0,
                decoder_layerdrop=0.0,
                max_position_embeddings=max_position_embeddings,
                bos_token_id=special_tokens.eos_id,
                decoder_start_token_id=special_tokens.pad_id,
                pad_token_id=special_tokens.pad_id,
                eos_token_id=special_tokens.eos_id,
                forced_eos_token_id=special_tokens.eos_id,
            )
        )

    def forward(
        self,
        spectra: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        enc_hidden, enc_mask = self.spectra_encoder(spectra)
        vq_mask = enc_mask.bool()
        z_q, _, vq_loss = self.spec_vq(enc_hidden, mask=vq_mask)

        trans_input = z_q if self.translator_use_quantized_embedding else enc_hidden
        enc_outputs = self.translator.model.encoder(
            inputs_embeds=trans_input,
            attention_mask=enc_mask,
            return_dict=True,
        )

        out = self.translator(
            encoder_outputs=enc_outputs,
            attention_mask=enc_mask,
            labels=labels,
            return_dict=True,
        )

        recon = None
        if self.spectra_decoder is not None:
            recon = self.spectra_decoder(z_q)

        return out.loss, out.logits, recon, vq_loss

    def reconstruct_spectra(self, spectra: torch.Tensor) -> torch.Tensor:
        if self.spectra_decoder is None:
            raise RuntimeError("spectra_decoder is not enabled in SpecToMolTranslator")
        enc_hidden, enc_mask = self.spectra_encoder(spectra)
        z_q, _, _ = self.spec_vq(enc_hidden, mask=enc_mask.bool())
        return self.spectra_decoder(z_q)

    def generate(
        self,
        spectra: torch.Tensor,
        max_length: int,
        num_beams: int = 5,
        num_return_sequences: int = 1,
    ) -> torch.Tensor:
        enc_hidden, enc_mask = self.spectra_encoder(spectra)
        z_q, _, _ = self.spec_vq(enc_hidden, mask=enc_mask.bool())
        trans_input = z_q if self.translator_use_quantized_embedding else enc_hidden
        enc_outputs = self.translator.model.encoder(
            inputs_embeds=trans_input,
            attention_mask=enc_mask,
            return_dict=True,
        )
        return self.translator.generate(
            encoder_outputs=enc_outputs,
            attention_mask=enc_mask,
            max_length=max_length,
            num_beams=num_beams,
            num_return_sequences=num_return_sequences,
        )
