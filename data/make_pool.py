"""Build (or load) a cached pool of training scenes from data/scenes.py.

The pool is a reproducible function of the integer seeds it covers, stored in
chunks under data/downloads/pool/ (gitignored, regenerated on demand):

  images  uint8   [n, 3, 64, 64]   (image = images / 127.5 - 1)
  flow    float16 [n, 2, 64, 64]   (x, y flow of every pixel)
  driven  bool    [n, 64, 64]      (pixels of the driven part with a usable poke)
  fg      bool    [n, 64, 64]      (pixels not showing the background)

Usage:
  python data/make_pool.py --start 0 --n 100000            # build missing chunks
  from data.make_pool import load_pool; pool = load_pool(0, 100000)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.scenes import IMAGE_SIZE, make_scene  # noqa: E402

POOL_DIR = ROOT / "data" / "downloads" / "pool"
CHUNK = 10_000


def _chunk_path(start: int, n: int, pool_dir: Path) -> Path:
    return pool_dir / f"scenes_{start:08d}_{n:06d}.pt"


def build_chunk(start: int, n: int, pool_dir: Path = POOL_DIR, verbose: bool = True) -> Path:
    path = _chunk_path(start, n, pool_dir)
    if path.exists():
        return path
    pool_dir.mkdir(parents=True, exist_ok=True)
    s = IMAGE_SIZE
    images = np.zeros((n, 3, s, s), dtype=np.uint8)
    flow = np.zeros((n, 2, s, s), dtype=np.float16)
    driven = np.zeros((n, s, s), dtype=bool)
    fg = np.zeros((n, s, s), dtype=bool)
    t0 = time.time()
    for i in range(n):
        sc = make_scene(start + i)
        images[i] = sc["image_u8"]
        flow[i] = sc["flow"].transpose(2, 0, 1).astype(np.float16)
        driven[i] = sc["driven"]
        fg[i] = sc["foreground"]
        if verbose and (i + 1) % 2000 == 0:
            print(f"[pool] {start + i + 1 - start}/{n} scenes of chunk {start} "
                  f"({(time.time() - t0) / (i + 1) * 1000:.2f} ms/scene)", flush=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"images": torch.from_numpy(images), "flow": torch.from_numpy(flow),
                "driven": torch.from_numpy(driven), "fg": torch.from_numpy(fg),
                "start": start, "n": n}, tmp)
    tmp.rename(path)
    return path


def build_pool(start: int, n: int, pool_dir: Path = POOL_DIR) -> list[Path]:
    paths = []
    for s in range(start, start + n, CHUNK):
        paths.append(build_chunk(s, min(CHUNK, start + n - s), pool_dir))
    return paths


def load_pool(start: int, n: int, pool_dir: Path = POOL_DIR, device="cpu") -> dict[str, torch.Tensor]:
    """Load (building if needed) the scenes with seeds [start, start + n), moved to ``device``."""
    keys = ("images", "flow", "driven", "fg")
    parts = []
    for p in build_pool(start, n, pool_dir):
        chunk = torch.load(p, weights_only=True)
        parts.append({k: chunk[k].to(device) for k in keys})
        del chunk
    return {k: torch.cat([p[k] for p in parts], dim=0) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--pool-dir", default=str(POOL_DIR))
    args = ap.parse_args()
    t0 = time.time()
    paths = build_pool(args.start, args.n, Path(args.pool_dir))
    print(f"[pool] {len(paths)} chunk(s) ready in {time.time() - t0:.1f}s under {args.pool_dir}")


if __name__ == "__main__":
    main()
