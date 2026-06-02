"""Compact Flow Poke Transformer implementation for the reproduction benchmark."""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


def squareplus(x: torch.Tensor) -> torch.Tensor:
    return (x + torch.sqrt(x * x + 4.0)) / 2.0


class FourierFlow(nn.Module):
    def __init__(self, width: int, flow_dim: int = 2):
        super().__init__()
        self.register_buffer("freq", 2 * math.pi * (torch.arange(width // 4) + 1).float())
        self.out_dim = flow_dim * 2 * (width // 4)

    def forward(self, flow: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(flow)[..., None] * self.freq
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1).flatten(-2)


class CompactFPT(nn.Module):
    """FPT with sparse poke/query tokens, image cross-attention, and full-cov GMM head."""

    def __init__(self, width: int = 128, depth: int = 4, heads: int = 4, components: int = 4):
        super().__init__()
        self.components = components
        self.width = width
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, width // 2, 5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(width // 2, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
        )
        self.flow_emb = FourierFlow(width)
        self.query_token = nn.Parameter(torch.randn(width) * 0.02)
        self.in_proj = nn.Linear(2 + self.flow_emb.out_dim + width + 1, width)
        enc = nn.TransformerEncoderLayer(width, heads, dim_feedforward=width * 3, activation="gelu", batch_first=True, norm_first=True)
        self.self_layers = nn.ModuleList([enc if i == 0 else nn.TransformerEncoderLayer(width, heads, dim_feedforward=width * 3, activation="gelu", batch_first=True, norm_first=True) for i in range(depth)])
        self.cross_attn = nn.ModuleList([nn.MultiheadAttention(width, heads, batch_first=True) for _ in range(depth)])
        self.cross_norm = nn.ModuleList([nn.LayerNorm(width) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, components * 6))

    def embed_image(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.image_encoder(image)
        b, c, h, w = feat.shape
        yy, xx = torch.meshgrid(
            (torch.arange(h, device=image.device) + 0.5) / h,
            (torch.arange(w, device=image.device) + 0.5) / w,
            indexing="ij",
        )
        pos = torch.stack([xx, yy], dim=-1).reshape(1, h * w, 2).expand(b, -1, -1)
        return feat.flatten(2).transpose(1, 2), pos

    def _sample_local(self, feat_tokens: torch.Tensor, token_pos: torch.Tensor, grid_hw: int) -> torch.Tensor:
        b, l, _ = token_pos.shape
        feat = feat_tokens.transpose(1, 2).reshape(b, self.width, grid_hw, grid_hw)
        return F.grid_sample(feat, token_pos[:, :, None].mul(2).sub(1), align_corners=True, padding_mode="border").squeeze(-1).transpose(1, 2)

    def forward(self, image: torch.Tensor, poke_pos: torch.Tensor, poke_flow: torch.Tensor, query_pos: torch.Tensor, camera_static: torch.Tensor | None = None) -> MixtureSameFamily:
        b, n_p, _ = poke_pos.shape
        n_q = query_pos.shape[1]
        img_tokens, _ = self.embed_image(image)
        grid_hw = int(math.sqrt(img_tokens.shape[1]))
        all_pos = torch.cat([poke_pos, query_pos], dim=1)
        local = self._sample_local(img_tokens, all_pos, grid_hw)
        flow = torch.cat([poke_flow, torch.zeros(b, n_q, 2, device=image.device)], dim=1)
        flow_emb = self.flow_emb(flow)
        is_query = torch.cat([torch.zeros(b, n_p, 1, device=image.device), torch.ones(b, n_q, 1, device=image.device)], dim=1)
        token = self.in_proj(torch.cat([all_pos, flow_emb, local, is_query], dim=-1))
        token[:, n_p:] = token[:, n_p:] + self.query_token

        # Query-causal inference mask: pokes attend causally to previous pokes;
        # each query sees all pokes plus its own query token, but not other queries.
        l = n_p + n_q
        mask = torch.full((l, l), float("-inf"), device=image.device)
        if n_p:
            mask[:n_p, :n_p] = torch.triu(torch.full((n_p, n_p), float("-inf"), device=image.device), diagonal=1)
            mask[:n_p, :n_p] = mask[:n_p, :n_p].masked_fill(mask[:n_p, :n_p] != float("-inf"), 0.0)
        mask[n_p:, :n_p] = 0.0
        q_eye = torch.eye(n_q, device=image.device, dtype=torch.bool)
        mask[n_p:, n_p:] = torch.zeros((n_q, n_q), device=image.device).masked_fill(~q_eye, float("-inf"))
        for layer, ca, norm in zip(self.self_layers, self.cross_attn, self.cross_norm):
            token = layer(token, src_mask=mask)
            token = token + ca(norm(token), img_tokens, img_tokens, need_weights=False)[0]
        return self.to_distribution(self.out(token[:, n_p:]))

    def to_distribution(self, params: torch.Tensor) -> MixtureSameFamily:
        b, l, _ = params.shape
        p = params.double().reshape(b, l, self.components, 6)
        logits = p[..., 0]
        loc = p[..., 1:3]
        tril_vals = p[..., 3:6]
        tril = torch.zeros(b, l, self.components, 2, 2, dtype=torch.double, device=params.device)
        tril[..., 0, 0] = squareplus(tril_vals[..., 0]) + 1e-4
        tril[..., 1, 0] = tril_vals[..., 1]
        tril[..., 1, 1] = squareplus(tril_vals[..., 2]) + 1e-4
        return MixtureSameFamily(Categorical(logits=logits), MultivariateNormal(loc, scale_tril=tril))
