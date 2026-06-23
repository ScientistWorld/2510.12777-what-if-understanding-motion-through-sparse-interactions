"""Scaled Flow Poke Transformer wrapper for the reproduction benchmark.

The active model reuses the upstream FPT implementation in
``method/flow-poke-transformer`` so the tokenization, RoPE attention,
camera-static conditioning, and full-covariance GMM head match the paper's
computation. The only scale substitution is the image feature extractor:
the paper uses DINOv2 features, while this benchmark uses a small local patch
encoder to avoid runtime internet downloads on compute nodes.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal


_OFFICIAL_REPO = Path(__file__).resolve().parents[1] / "flow-poke-transformer"
if str(_OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL_REPO))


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


class LocalImageFeatureExtractor(nn.Module):
    """Drop-in non-downloading image token extractor for upstream FPT.

    It intentionally keeps the same public interface as the upstream
    ``DinoFeatureExtractor``: an ``embed_dim`` attribute and a forward pass
    returning ``B, D, H, W`` image tokens.
    """

    def __init__(
        self,
        image_size: int = 64,
        embed_dim: int = 64,
        patch_size: int = 8,
        requires_grad: bool = True,
        **_: object,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.net = nn.Sequential(
            nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size),
            nn.GELU(),
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1),
        )
        for parameter in self.parameters():
            parameter.requires_grad = bool(requires_grad)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            imgs = F.interpolate(imgs, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return self.net(imgs)


class OfficialTinyFPT(nn.Module):
    """Small-scale upstream Flow Poke Transformer used by the reproduction.

    This class keeps the paper's FPT computation path and only reduces model
    width/depth plus image-feature backbone size for the synthetic benchmark.
    """

    def __init__(
        self,
        width: int = 64,
        depth: int = 2,
        d_head: int = 16,
        components: int = 4,
        image_size: int = 64,
        image_embed_dim: int = 64,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        import flow_poke.model as official_model

        original_extractor = official_model.DinoFeatureExtractor
        official_model.DinoFeatureExtractor = LocalImageFeatureExtractor
        try:
            self.inner = official_model.FlowPokeTransformer(
                width=width,
                depth=depth,
                n_components=components,
                train_image_feature_extractor=True,
                layer_params={"d_head": d_head},
                img_embedder_params={
                    "image_size": image_size,
                    "embed_dim": image_embed_dim,
                    "patch_size": patch_size,
                },
            )
        finally:
            official_model.DinoFeatureExtractor = original_extractor
        self.components = components
        self.width = width
        self.depth = depth
        self.d_head = d_head
        self.image_embed_dim = image_embed_dim

    @staticmethod
    def _query_causal_mask(n_pokes: int, n_queries: int, device: torch.device) -> torch.Tensor:
        length = n_pokes + n_queries
        mask = torch.full((1, 1, length, length), float("-inf"), device=device)
        if n_pokes:
            poke_mask = torch.triu(torch.full((n_pokes, n_pokes), float("-inf"), device=device), diagonal=1)
            poke_mask = poke_mask.masked_fill(poke_mask != float("-inf"), 0.0)
            mask[:, :, :n_pokes, :n_pokes] = poke_mask
            mask[:, :, n_pokes:, :n_pokes] = 0.0
        if n_queries:
            eye = torch.eye(n_queries, device=device, dtype=torch.bool)
            mask[:, :, n_pokes:, n_pokes:] = torch.zeros((n_queries, n_queries), device=device).masked_fill(
                ~eye, float("-inf")
            )
        return mask

    @staticmethod
    def _nested_query_causal_mask(n_pokes: int, n_queries_per_context: int, device: torch.device) -> torch.Tensor:
        """Paper training mask for nested poke contexts.

        Token order is ``[pokes, query_group_0, query_group_1, ...]``. Poke
        tokens attend causally to previous pokes. Query group 0 is
        unconditional; query group i sees the first i poke tokens. Queries do
        not attend to other queries, except for their own diagonal token.
        """
        n_queries = n_pokes * n_queries_per_context
        length = n_pokes + n_queries
        allowed = torch.zeros((length, length), dtype=torch.bool, device=device)
        if n_pokes:
            allowed[:n_pokes, :n_pokes] = torch.tril(torch.ones((n_pokes, n_pokes), dtype=torch.bool, device=device))
        for group in range(n_pokes):
            start = n_pokes + group * n_queries_per_context
            end = start + n_queries_per_context
            if group:
                allowed[start:end, :group] = True
            allowed[start:end, start:end] = torch.eye(n_queries_per_context, dtype=torch.bool, device=device)
        return torch.zeros((1, 1, length, length), device=device).masked_fill(~allowed[None, None], float("-inf"))

    def forward(
        self,
        image: torch.Tensor,
        poke_pos: torch.Tensor,
        poke_flow: torch.Tensor,
        query_pos: torch.Tensor,
        camera_static: torch.Tensor | None = None,
    ) -> MixtureSameFamily:
        if camera_static is None:
            camera_static = torch.ones(image.shape[0], dtype=torch.bool, device=image.device)
        d_img = self.inner.embed_image(image)
        batch, n_pokes, flow_dim = poke_flow.shape
        n_queries = query_pos.shape[1]
        pos = torch.cat([poke_pos, query_pos], dim=1)
        flow = torch.cat([poke_flow, poke_flow.new_zeros((batch, n_queries, flow_dim))], dim=1)
        is_query = torch.cat(
            [
                torch.zeros((batch, n_pokes), dtype=torch.bool, device=image.device),
                torch.ones((batch, n_queries), dtype=torch.bool, device=image.device),
            ],
            dim=1,
        )
        mask = self._query_causal_mask(n_pokes, n_queries, image.device)
        return self.inner(pos, flow, is_query, camera_static, mask, d_img)[:, n_pokes:]

    def forward_nested_training(
        self,
        image: torch.Tensor,
        poke_pos: torch.Tensor,
        poke_flow: torch.Tensor,
        query_pos: torch.Tensor,
        camera_static: torch.Tensor | None = None,
    ) -> MixtureSameFamily:
        """Run the upstream FPT nested training protocol at reduced scale.

        ``query_pos`` has shape ``[batch, n_pokes, n_queries, 2]`` and is
        flattened after the poke tokens, matching the official training step.
        The returned distribution corresponds only to the flattened queries.
        """
        if camera_static is None:
            camera_static = torch.ones(image.shape[0], dtype=torch.bool, device=image.device)
        d_img = self.inner.embed_image(image)
        batch, n_pokes, flow_dim = poke_flow.shape
        n_queries_per_context = query_pos.shape[2]
        flat_query_pos = query_pos.flatten(1, 2)
        flat_query_flow = poke_flow.new_zeros((batch, flat_query_pos.shape[1], flow_dim))
        pos = torch.cat([poke_pos, flat_query_pos], dim=1)
        flow = torch.cat([poke_flow, flat_query_flow], dim=1)
        is_query = torch.cat(
            [
                torch.zeros((batch, n_pokes), dtype=torch.bool, device=image.device),
                torch.ones((batch, flat_query_pos.shape[1]), dtype=torch.bool, device=image.device),
            ],
            dim=1,
        )
        mask = self._nested_query_causal_mask(n_pokes, n_queries_per_context, image.device)
        return self.inner(pos, flow, is_query, camera_static, mask, d_img)[:, n_pokes:]
