"""Procedural articulated-motion data for the sparse-interaction motion gym.

The original paper evaluates on Drag-A-Move and face videos. This compact
dataset preserves the relevant problem structure for a reproducible benchmark:
an image contains articulated parts, sparse pokes specify local motion, and the
target is a pointwise distribution / dense flow over the scene.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterator

import numpy as np
import torch


@dataclass(frozen=True)
class ArticulatedConfig:
    image_size: int = 64
    grid_size: int = 16
    max_parts: int = 3
    flow_scale: float = 0.20


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _rect_mask(xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, w: float, h: float, angle: float) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    x = xx - cx
    y = yy - cy
    xr = ca * x + sa * y
    yr = -sa * x + ca * y
    return (np.abs(xr) <= w / 2) & (np.abs(yr) <= h / 2)


def make_sample(seed: int, cfg: ArticulatedConfig = ArticulatedConfig()) -> dict[str, torch.Tensor]:
    """Generate one stochastic articulated scene with two possible futures."""
    r = _rng(seed)
    h = w = cfg.image_size
    ys, xs = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    image = np.zeros((3, h, w), dtype=np.float32) - 0.85
    part_id = np.zeros((h, w), dtype=np.int64) - 1

    n_parts = int(r.integers(2, cfg.max_parts + 1))
    base_x = float(r.uniform(0.25, 0.36))
    base_y = float(r.uniform(0.38, 0.62))
    link_angle = float(r.uniform(-0.8, 0.8))
    colors = np.array([[0.85, -0.2, -0.2], [-0.1, 0.75, 0.2], [0.1, 0.25, 0.9]], dtype=np.float32)
    centers = []
    for i in range(n_parts):
        cx = base_x + i * 0.15 * math.cos(link_angle) + float(r.normal(0, 0.012))
        cy = base_y + i * 0.15 * math.sin(link_angle) + float(r.normal(0, 0.012))
        centers.append((cx, cy))
        mask = _rect_mask(xs, ys, cx, cy, 0.30, 0.20, link_angle + float(r.normal(0, 0.08)))
        image[:, mask] = colors[i % len(colors), :, None]
        part_id[mask] = i

    # Poke the first visible part. Future mode 0: only local part moves.
    # Future mode 1: the linked chain follows, with decreasing magnitude.
    direction = r.normal(size=2)
    direction /= np.linalg.norm(direction) + 1e-8
    magnitude = float(r.uniform(0.10, cfg.flow_scale))
    base_flow = direction.astype(np.float32) * magnitude
    mode = int(r.integers(0, 2))
    flow = np.zeros((h, w, 2), dtype=np.float32)
    moving = np.zeros((h, w), dtype=bool)
    for i in range(n_parts):
        mask = part_id == i
        if not mask.any():
            continue
        if i == 0 or mode == 1:
            attenuation = 1.0 if i == 0 else 0.70 ** i
            flow[mask] = base_flow * attenuation
            moving[mask] = True

    poke_candidates = np.argwhere(part_id == 0)
    py, px = poke_candidates[int(r.integers(0, len(poke_candidates)))]
    poke_pos = np.array([[(px + 0.5) / w, (py + 0.5) / h]], dtype=np.float32)
    poke_flow = flow[py, px][None].astype(np.float32)

    gy, gx = np.meshgrid((np.arange(cfg.grid_size) + 0.5) / cfg.grid_size, (np.arange(cfg.grid_size) + 0.5) / cfg.grid_size, indexing="ij")
    query_pos = np.stack([gx, gy], axis=-1).reshape(-1, 2).astype(np.float32)
    qx = np.clip((query_pos[:, 0] * w).astype(np.int64), 0, w - 1)
    qy = np.clip((query_pos[:, 1] * h).astype(np.int64), 0, h - 1)
    query_flow = flow[qy, qx].astype(np.float32)
    moving_query = moving[qy, qx].astype(np.float32)

    return {
        "image": torch.from_numpy(image),
        "poke_pos": torch.from_numpy(poke_pos),
        "poke_flow": torch.from_numpy(poke_flow),
        "query_pos": torch.from_numpy(query_pos),
        "query_flow": torch.from_numpy(query_flow),
        "moving_mask": torch.from_numpy(moving_query),
        "query_weight": torch.from_numpy((1.0 + 8.0 * moving_query).astype(np.float32)),
        "mode": torch.tensor(mode, dtype=torch.long),
    }


class ArticulatedDataset(torch.utils.data.Dataset):
    def __init__(self, n: int, seed: int = 0, cfg: ArticulatedConfig = ArticulatedConfig()):
        self.n = int(n)
        self.seed = int(seed)
        self.cfg = cfg

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return make_sample(self.seed + idx, self.cfg)


def loader(
    n: int,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
    num_workers: int = 2,
    cfg: ArticulatedConfig = ArticulatedConfig(),
) -> Iterator[dict[str, torch.Tensor]]:
    ds = ArticulatedDataset(n=n, seed=seed, cfg=cfg)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
