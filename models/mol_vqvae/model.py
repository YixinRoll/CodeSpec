from __future__ import annotations

import torch
from torch import nn

from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

from models.vector_quantize_pytorch import VectorQuantize


class DenseGraphBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, use_edge: bool = True) -> None:
        super().__init__()
        self.use_edge = use_edge

        self.msg_proj = nn.Linear(dim, dim)
        self.edge_proj = nn.Linear(dim, dim) if use_edge else None

        self.update = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        adj_mask: torch.Tensor,
        edge_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, N, D], message source is node j for every (i, j)
        msg = self.msg_proj(x).unsqueeze(1).expand(-1, x.shape[1], -1, -1)

        if self.use_edge and edge_emb is not None:
            msg = msg + self.edge_proj(edge_emb)

        msg = msg.masked_fill(~adj_mask.unsqueeze(-1), 0.0)

        denom = adj_mask.sum(dim=2, keepdim=False).clamp_min(1).unsqueeze(-1).to(x.dtype)
        agg = msg.sum(dim=2) / denom

        h = torch.cat([x, agg], dim=-1)
        delta = self.update(h)
        out = self.norm(x + delta)

        out = out.masked_fill(~node_mask.unsqueeze(-1), 0.0)
        return out


class MolGraphVQVAE(nn.Module):
    def __init__(
        self,
        num_atom_types: int,
        num_bond_types: int,
        max_num_nodes: int,
        d_model: int = 256,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 4,
        dropout: float = 0.1,
        codebook_size: int = 1024,
        commitment_weight: float = 1.0,
        gru_layers: int = 1,
    ) -> None:
        super().__init__()

        self.num_atom_types = num_atom_types
        self.num_bond_types = num_bond_types
        self.max_num_nodes = max_num_nodes
        self.d_model = d_model

        self.atom_encoder = AtomEncoder(emb_dim=d_model)
        self.bond_encoder = BondEncoder(emb_dim=d_model)

        self.encoder_blocks = nn.ModuleList(
            [DenseGraphBlock(dim=d_model, dropout=dropout, use_edge=True) for _ in range(num_encoder_layers)]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.vq = VectorQuantize(
            dim=d_model,
            codebook_size=codebook_size,
            commitment_weight=commitment_weight,
            decay=0.99,
            kmeans_init=True,
            kmeans_iters=10,
            threshold_ema_dead_code=0,
            channel_last=True,
        )

        self.position_base = 10.0
        self.position_max_len = 32
        self.register_buffer(
            "position_encoding",
            self._build_cosine_position_encoding(
                max_len=self.position_max_len,
                dim=d_model,
                base=self.position_base,
            ),
        )
        self.decoder_blocks = nn.ModuleList(
            [DenseGraphBlock(dim=d_model, dropout=dropout, use_edge=False) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        self.atom_head = nn.Linear(d_model, num_atom_types)
        self.bond_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_bond_types),
        )

    @staticmethod
    def _build_cosine_position_encoding(max_len: int, dim: int, base: float) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        dim_ids = torch.arange(dim, dtype=torch.float32).unsqueeze(0)
        denom = torch.pow(base, (2.0 * torch.floor(dim_ids / 2.0)) / dim)
        return torch.cos(position / denom)

    def _make_edge_embeddings(self, bond_feat: torch.Tensor, edge_exists: torch.Tensor) -> torch.Tensor:
        bsz, n_nodes, _, _ = bond_feat.shape
        device = bond_feat.device
        edge_emb = torch.zeros(bsz, n_nodes, n_nodes, self.d_model, device=device)

        if edge_exists.any():
            flat_feat = bond_feat[edge_exists]
            edge_emb[edge_exists] = self.bond_encoder(flat_feat)

        return edge_emb

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        atom_feat = batch["atom_feat"]
        atom_mask = batch["atom_mask"]
        bond_feat = batch["bond_feat"]
        edge_exists = batch["bond_type"] > 0

        bsz, n_nodes, _ = atom_feat.shape

        node = self.atom_encoder(atom_feat.reshape(-1, atom_feat.shape[-1])).reshape(bsz, n_nodes, self.d_model)
        edge_emb = self._make_edge_embeddings(bond_feat, edge_exists)

        for block in self.encoder_blocks:
            node = block(node, node_mask=atom_mask, adj_mask=edge_exists, edge_emb=edge_emb)

        z_e = self.encoder_norm(node)

        z_q, vq_indices, vq_loss = self.vq(z_e, mask=atom_mask)

        if n_nodes > self.position_max_len:
            raise ValueError(
                f"n_nodes ({n_nodes}) exceeds cosine position max length ({self.position_max_len})."
            )

        pos = self.position_encoding[:n_nodes].unsqueeze(0).to(device=atom_feat.device, dtype=z_q.dtype)
        dec = z_q + pos
        dec = dec.masked_fill(~atom_mask.unsqueeze(-1), 0.0)

        full_adj_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)
        eye = torch.eye(n_nodes, device=atom_feat.device, dtype=torch.bool).unsqueeze(0)
        full_adj_mask = full_adj_mask & (~eye)

        for block in self.decoder_blocks:
            dec = block(dec, node_mask=atom_mask, adj_mask=full_adj_mask, edge_emb=None)

        dec = self.decoder_norm(dec)

        atom_logits = self.atom_head(dec)

        hi = dec.unsqueeze(2).expand(-1, -1, n_nodes, -1)
        hj = dec.unsqueeze(1).expand(-1, n_nodes, -1, -1)
        bond_logits = self.bond_head(torch.cat([hi, hj], dim=-1))

        # Make bond prediction symmetric.
        bond_logits = 0.5 * (bond_logits + bond_logits.transpose(1, 2))

        return {
            "atom_logits": atom_logits,
            "bond_logits": bond_logits,
            "vq_indices": vq_indices,
            "vq_loss": vq_loss,
        }
