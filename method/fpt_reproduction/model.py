"""Scaled Flow Poke Transformer built from the upstream implementation.

``OfficialTinyFPT`` instantiates ``flow_poke.model.FlowPokeTransformer`` from
``method/flow-poke-transformer`` (the authors' code): Fourier poke embedding,
learned query token, per-token image features, 2D axial RoPE self-attention
with the query-causal mask, RoPE cross-attention to image tokens, AdaRMSNorm
camera-static conditioning, SwiGLU FFNs, and the full-covariance GMM head.

The only substitution is the image encoder. The paper initialises a ViT-B
image encoder from DINOv2-R and trains it jointly; its ablation (Tab. A) also
trains the encoder from scratch. Here the encoder is the upstream DINOv2 ViT
class at small scale, randomly initialised and trained jointly ("trained from
scratch"), since the benchmark images are 64x64 synthetic scenes and compute
nodes have no internet. A small convolutional patch encoder is kept as an
option.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

_OFFICIAL_REPO = Path(__file__).resolve().parents[1] / "flow-poke-transformer"
if str(_OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(_OFFICIAL_REPO))

torch.distributions.Distribution.set_default_validate_args(False)


class LocalImageFeatureExtractor(nn.Module):
    """Small convolutional patch encoder returning ``B, D, H/p, W/p`` tokens."""

    def __init__(self, image_size: int = 64, embed_dim: int = 64, patch_size: int = 8,
                 requires_grad: bool = True, **_: object) -> None:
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
        self.requires_grad_(bool(requires_grad))

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            imgs = F.interpolate(imgs, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return self.net(imgs)


class TinyViTFeatureExtractor(nn.Module):
    """Upstream DINOv2 ViT architecture at small scale, trained from scratch.

    Same interface as the upstream ``DinoFeatureExtractor``: ``embed_dim`` and
    a forward returning patch tokens as ``B, D, H/p, W/p``.
    """

    def __init__(self, image_size: int = 64, embed_dim: int = 128, patch_size: int = 4, depth: int = 4,
                 num_heads: int = 4, requires_grad: bool = True, **_: object) -> None:
        super().__init__()
        from flow_poke.dinov2 import DinoVisionTransformer, SwiGLUFFN

        self.image_size = int(image_size)
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.model = DinoVisionTransformer(
            img_size=self.image_size, patch_size=self.patch_size, embed_dim=self.embed_dim, depth=int(depth),
            num_heads=int(num_heads), mlp_ratio=3.0, ffn_layer=SwiGLUFFN, init_values=None,
            interpolate_antialias=False, interpolate_offset=0.0,
        )
        # the upstream class expects pretrained weights; initialise like a fresh ViT
        nn.init.trunc_normal_(self.model.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.model.cls_token, std=0.02)
        self.requires_grad_(bool(requires_grad))

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            imgs = F.interpolate(imgs, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        tokens = self.model.forward_features(imgs)["x_norm_patchtokens"]
        b, n, d = tokens.shape
        side = self.image_size // self.patch_size
        return tokens.transpose(1, 2).reshape(b, d, side, side)


class OfficialTinyFPT(nn.Module):
    """Upstream FlowPokeTransformer at reduced width/depth with a local image encoder."""

    def __init__(self, width: int = 128, depth: int = 4, d_head: int = 32, components: int = 4,
                 image_size: int = 64, image_encoder: str = "vit", image_embed_dim: int = 128,
                 patch_size: int = 4, image_depth: int = 4, image_heads: int = 4) -> None:
        super().__init__()
        import flow_poke.model as official_model

        extractor = TinyViTFeatureExtractor if image_encoder == "vit" else LocalImageFeatureExtractor
        original_extractor = official_model.DinoFeatureExtractor
        official_model.DinoFeatureExtractor = extractor
        try:
            self.inner = official_model.FlowPokeTransformer(
                width=width,
                depth=depth,
                n_components=components,
                train_image_feature_extractor=True,
                layer_params={"d_head": d_head},
                img_embedder_params={
                    "image_size": image_size, "embed_dim": image_embed_dim, "patch_size": patch_size,
                    "depth": image_depth, "num_heads": image_heads,
                },
            )
        finally:
            official_model.DinoFeatureExtractor = original_extractor
        self.components = components

    # -- attention masks (boolean: True = may attend) ---------------------------------------------

    @staticmethod
    def inference_mask(n_pokes: int, n_queries: int, device) -> torch.Tensor:
        """Pokes attend causally to pokes; each query sees every poke and itself."""
        length = n_pokes + n_queries
        allowed = torch.zeros((length, length), dtype=torch.bool, device=device)
        if n_pokes:
            allowed[:n_pokes, :n_pokes] = torch.tril(torch.ones((n_pokes, n_pokes), dtype=torch.bool, device=device))
            allowed[n_pokes:, :n_pokes] = True
        idx = torch.arange(n_pokes, length, device=device)
        allowed[idx, idx] = True
        return allowed[None, None]

    @staticmethod
    def nested_mask(n_pokes: int, n_queries_per_context: int, device) -> torch.Tensor:
        """Paper's query-causal training mask (Fig. A).

        Token order is ``[pokes, query_group_0, ..., query_group_{n_pokes-1}]``.
        Pokes attend causally to pokes; query group g sees the first g pokes
        (group 0 is unconditional) and itself, never other queries.
        """
        n_q = n_pokes * n_queries_per_context
        length = n_pokes + n_q
        allowed = torch.zeros((length, length), dtype=torch.bool, device=device)
        allowed[:n_pokes, :n_pokes] = torch.tril(torch.ones((n_pokes, n_pokes), dtype=torch.bool, device=device))
        for g in range(n_pokes):
            s = n_pokes + g * n_queries_per_context
            if g:
                allowed[s:s + n_queries_per_context, :g] = True
        idx = torch.arange(n_pokes, length, device=device)
        allowed[idx, idx] = True
        return allowed[None, None]

    # -- forward passes ----------------------------------------------------------------------------

    def embed_image(self, image: torch.Tensor) -> dict:
        return self.inner.embed_image(image)

    def _run(self, pos, flow, n_pokes, mask, d_img):
        b, length, _ = pos.shape
        is_query = torch.zeros((b, length), dtype=torch.bool, device=pos.device)
        is_query[:, n_pokes:] = True
        camera_static = torch.ones(b, dtype=torch.bool, device=pos.device)
        return self.inner(pos, flow, is_query, camera_static, mask, d_img)[:, n_pokes:]

    def forward(self, image, poke_pos, poke_flow, query_pos, d_img: dict | None = None):
        """Distribution of the flow at every query given all pokes (queries are independent)."""
        if d_img is None:
            d_img = self.embed_image(image)
        b, n_p, _ = poke_pos.shape
        n_q = query_pos.shape[1]
        pos = torch.cat([poke_pos, query_pos], dim=1)
        flow = torch.cat([poke_flow, poke_flow.new_zeros((b, n_q, 2))], dim=1)
        return self._run(pos, flow, n_p, self.inference_mask(n_p, n_q, image.device), d_img)

    def forward_nested_training(self, image, poke_pos, poke_flow, query_pos):
        """Nested teacher-forced layout: ``query_pos`` is ``[B, n_pokes, n_q, 2]``."""
        d_img = self.embed_image(image)
        b, n_p, _ = poke_pos.shape
        n_q = query_pos.shape[2]
        flat_q = query_pos.flatten(1, 2)
        pos = torch.cat([poke_pos, flat_q], dim=1)
        flow = torch.cat([poke_flow, poke_flow.new_zeros((b, flat_q.shape[1], 2))], dim=1)
        return self._run(pos, flow, n_p, self.nested_mask(n_p, n_q, image.device), d_img)


# -------------------------------------------------------------------------------------------------
# The paper's released model (FPT-Base, 220M parameters), built offline.
# -------------------------------------------------------------------------------------------------

def _offline_dino_extractor_class():
    """Upstream ``DinoFeatureExtractor`` without the ``torch.hub`` download.

    Builds the same DINOv2-R ViT-B/14 architecture (518 px position grid, 4
    register tokens) with random weights; the released FPT checkpoint holds the
    trained encoder weights, which are loaded afterwards. ``forward`` (resize,
    ImageNet normalisation, patch tokens) is the upstream one.
    """
    from flow_poke.dinov2 import DinoFeatureExtractor, vit_base_reg

    class OfflineDinoFeatureExtractor(DinoFeatureExtractor):
        def __init__(self, image_size: int = 448, model_version: str = "dinov2_vitb14_reg",
                     requires_grad: bool = False) -> None:
            nn.Module.__init__(self)
            if model_version != "dinov2_vitb14_reg":
                raise ValueError(model_version)
            self.model_version = model_version
            self.image_size = int(image_size)
            self.model = vit_base_reg(img_size=518, init_values=1.0)  # as torch.hub dinov2_vitb14_reg
            self.embed_dim = 768
            self.model.requires_grad_(bool(requires_grad))
            self.model.train(bool(requires_grad))

    return OfflineDinoFeatureExtractor


class ReleasedFPT(OfficialTinyFPT):
    """``FlowPokeTransformer_Base`` (width 768, depth 12, DINOv2-R ViT-B/14 encoder), the paper's model.

    Same wrapper interface as ``OfficialTinyFPT``. ``image_size`` is the
    encoder input resolution (the 64x64 benchmark images are resized to it by
    the upstream extractor; 224 -> a 16x16 token grid, 448 -> 32x32).
    """

    def __init__(self, image_size: int = 224, components: int = 4) -> None:
        nn.Module.__init__(self)
        import flow_poke.model as official_model

        original_extractor = official_model.DinoFeatureExtractor
        official_model.DinoFeatureExtractor = _offline_dino_extractor_class()
        try:
            self.inner = official_model.FlowPokeTransformer_Base(
                n_components=components,
                train_image_feature_extractor=True,
                img_embedder_params={"image_size": int(image_size)},
            )
        finally:
            official_model.DinoFeatureExtractor = original_extractor
        self.components = components

    def load_released(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.inner.load_state_dict(state["model"], strict=True)
