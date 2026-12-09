"""Render example scenes and print generator statistics (audit aid, not part of the gym).

python redteam/v2/inspect_scenes.py <out_dir>
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/user")
from data.scenes import make_instance, make_scene  # noqa: E402


def flow_rgb(flow, max_mag=0.2):
    mag = np.linalg.norm(flow, axis=-1)
    ang = (np.arctan2(flow[..., 1], flow[..., 0]) + np.pi) / (2 * np.pi)
    h6 = ang * 6.0
    i = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    v = np.clip(mag / max_mag, 0, 1)
    p, q, t = np.zeros_like(v), v * (1 - f), v * f
    rgb = np.select([i[..., None] == k for k in range(6)],
                    [np.stack(c, -1) for c in [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]])
    return (rgb * 255).astype(np.uint8)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i in range(12):
        inst = make_instance([0xD15C, i], 5)
        sc = make_scene([0xD15C, 100 + i])
        img = ((sc["image"].transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8)
        fl = flow_rgb(sc["flow"])
        mv = np.repeat((sc["moving"] * 255).astype(np.uint8)[..., None], 3, -1)
        dr = np.repeat((sc["driven"] * 255).astype(np.uint8)[..., None], 3, -1)
        row = np.concatenate([img, fl, mv, dr], axis=1)
        tiles.append(np.kron(row, np.ones((4, 4, 1), dtype=np.uint8)))
        del inst
    Image.fromarray(np.concatenate(tiles[:6], 0)).save(out / "scenes_a.png")
    Image.fromarray(np.concatenate(tiles[6:], 0)).save(out / "scenes_b.png")

    t0 = time.time()
    stats = {"kind": {}, "child": 0, "loose": 0, "n_parts": [], "moving_frac": [], "moving_query": [],
             "flow_p50": [], "flow_p95": [], "fg_frac": []}
    n = 300
    for i in range(n):
        sc = make_scene(10_000_000 + i)
        info = sc["info"]
        stats["kind"][info["driven_kind"]] = stats["kind"].get(info["driven_kind"], 0) + 1
        stats["child"] += int(info["driven_has_child"])
        stats["loose"] += int(info["driven_child_loose"])
        stats["n_parts"].append(info["n_parts"])
        stats["moving_frac"].append(float(sc["moving"].mean()))
        stats["fg_frac"].append(float(sc["foreground"].mean()))
        mag = np.linalg.norm(sc["flow"], axis=-1)[sc["moving"]]
        stats["flow_p50"].append(float(np.median(mag)))
        stats["flow_p95"].append(float(np.percentile(mag, 95)))
    ms = (time.time() - t0) / n * 1000
    t1 = time.time()
    for i in range(100):
        make_instance([0x5EED, 1, i], 5)
    summary = {
        "ms_per_scene": round(ms, 2), "ms_per_instance": round((time.time() - t1) * 10, 2),
        "driven_kind": stats["kind"], "driven_has_child": stats["child"] / n, "driven_child_loose": stats["loose"] / n,
        "mean_parts": float(np.mean(stats["n_parts"])), "moving_frac_mean": float(np.mean(stats["moving_frac"])),
        "moving_frac_p10_p90": [float(np.percentile(stats["moving_frac"], 10)), float(np.percentile(stats["moving_frac"], 90))],
        "fg_frac_mean": float(np.mean(stats["fg_frac"])),
        "moving_flow_median": float(np.median(stats["flow_p50"])), "moving_flow_p95": float(np.median(stats["flow_p95"])),
        "deterministic": bool(np.array_equal(make_scene(5)["image_u8"], make_scene(5)["image_u8"])),
    }
    (out / "generator_stats.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
