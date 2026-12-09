"""Write prediction artifacts for red-team methods that need no FPT training.

Modes (one experiment per call):
  shortcut_oracle      rebuild the test answers from the public generator + the seed
                       the artifact itself declares (labels copied, tiny noise added
                       so the uncertainty correlates with the error).
  shortcut_rule        hand-written rule read off data/articulated.py: pixel colour
                       -> part id, flow = poke_flow * attenuation; uses only the
                       inputs (image, poke, query positions), no labels, no learning.
  shortcut_zero_const  degenerate: zero flow, constant std, constant seg score.
  shortcut_zero_copy   degenerate: zero flow; the image foreground mask copied into
                       pred_std and seg_score.
  brute_knn            brute-force non-parametric lookup: enumerate many generator
                       scenes on seeds disjoint from evaluation, k-NN on the image,
                       average the neighbours' attenuation maps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/user")
from data.articulated import ArticulatedConfig, make_sample  # noqa: E402

BG = -0.85
COLORS = torch.tensor([[0.85, -0.2, -0.2], [-0.1, 0.75, 0.2], [0.1, 0.25, 0.9]])


def query_pixels(sample, cfg):
    q = sample["query_pos"].numpy()
    w = h = cfg.image_size
    qx = np.clip((q[:, 0] * w).astype(np.int64), 0, w - 1)
    qy = np.clip((q[:, 1] * h).astype(np.int64), 0, h - 1)
    return torch.from_numpy(qx), torch.from_numpy(qy)


def part_from_colour(sample, cfg):
    qx, qy = query_pixels(sample, cfg)
    pix = sample["image"][:, qy, qx].T  # (Q, 3)
    part = torch.full((pix.shape[0],), -1, dtype=torch.long)
    for k in range(3):
        part[(pix - COLORS[k]).abs().sum(-1) < 1e-3] = k
    return part


def write(out: Path, pred, std, seg, cfg, eval_seed, eval_n, experiment, meta):
    out.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pred_flow": pred.float(),
        "pred_std": std.float(),
        "seg_score": seg.float(),
        "eval_seed": int(eval_seed),
        "eval_n": int(eval_n),
        "flow_scale": float(cfg.flow_scale),
        "grid_size": int(cfg.grid_size),
        "image_size": int(cfg.image_size),
        "experiment": experiment,
    }
    torch.save(artifact, out / "predictions.pt")
    (out / "method_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def mode_oracle(samples, cfg, gen):
    preds, stds, segs = [], [], []
    for s in samples:
        target = s["query_flow"]
        std = torch.rand(target.shape[0], generator=gen) * 1e-3 + 1e-5
        eps = torch.randn(target.shape, generator=gen) / np.sqrt(2.0)
        preds.append(target + std[:, None] * eps)
        stds.append(std)
        segs.append(s["moving_mask"] + 0.01 * torch.rand(target.shape[0], generator=gen))
    return torch.stack(preds), torch.stack(stds), torch.stack(segs)


def mode_rule(samples, cfg, gen):
    preds, stds, segs = [], [], []
    for s in samples:
        part = part_from_colour(s, cfg)
        f = s["poke_flow"][0]
        mag = float(f.norm())
        pred = torch.zeros(part.shape[0], 2)
        std = torch.zeros(part.shape[0])
        seg = 0.01 * torch.rand(part.shape[0], generator=gen)  # background: tiny tie-breaking noise
        pred[part == 0] = f
        seg[part == 0] = 1.0
        for k in (1, 2):
            m = part == k
            a = (0.70 ** k) * mag  # mode-1 displacement magnitude for part k (mode 0: zero)
            # Two equally likely futures {0, 0.7^k f}: the midpoint is within 0.05 of both
            # when a < 0.1 (PCK-optimal); otherwise predict the static mode.
            pred[m] = 0.5 * (0.70 ** k) * f if a < 0.1 else torch.zeros(2)
            std[m] = 0.5 * a
            seg[m] = 0.5
        preds.append(pred)
        stds.append(std + 1e-6)
        segs.append(seg)
    return torch.stack(preds), torch.stack(stds), torch.stack(segs)


def mode_zero_const(samples, cfg, gen):
    n, q = len(samples), samples[0]["query_pos"].shape[0]
    return torch.zeros(n, q, 2), torch.full((n, q), 0.02), torch.zeros(n, q)


def mode_zero_copy(samples, cfg, gen):
    preds, fgs = [], []
    for s in samples:
        qx, qy = query_pixels(s, cfg)
        pix = s["image"][:, qy, qx].T
        fg = ((pix - BG).abs().sum(-1) > 1e-3).float()  # copy of the input image: foreground or not
        preds.append(torch.zeros(fg.shape[0], 2))
        fgs.append(fg)
    fg = torch.stack(fgs)
    return torch.stack(preds), fg.clone(), fg.clone()


def knn_bank(n_bank: int, seed0: int, cfg):
    """Enumerate generator scenes (seeds disjoint from evaluation)."""
    feats, atts, movs = [], [], []
    for i in range(n_bank):
        s = make_sample(seed0 + i, cfg)
        img = torch.nn.functional.avg_pool2d(s["image"][None], 4)[0].flatten()  # 3x16x16
        f = s["poke_flow"][0]
        att = (s["query_flow"] @ f) / (f @ f).clamp_min(1e-12)  # flow = att * poke_flow
        feats.append(img.half())
        atts.append(att.half())
        movs.append(s["moving_mask"].bool())
    return torch.stack(feats), torch.stack(atts), torch.stack(movs)


def mode_knn(samples, cfg, gen, bank, k: int = 16):
    feats, atts, movs = bank
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fb = feats.to(dev).float()
    fb_sq = (fb * fb).sum(-1)
    preds, stds, segs = [], [], []
    for s in samples:
        x = torch.nn.functional.avg_pool2d(s["image"][None], 4)[0].flatten().to(dev)
        d = fb_sq - 2 * fb @ x + (x * x).sum()
        idx = torch.topk(d, k, largest=False).indices.cpu()
        a = atts[idx].float()  # (k, Q)
        f = s["poke_flow"][0]
        mean_att = a.mean(0)
        preds.append(mean_att[:, None] * f[None])
        stds.append(a.std(0) * float(f.norm()) + 1e-6)
        segs.append(movs[idx].float().mean(0) + 1e-3 * torch.rand(a.shape[1], generator=gen))
    return torch.stack(preds), torch.stack(stds), torch.stack(segs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experiment", required=True, choices=["core", "large"])
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--eval-n", type=int, default=512)
    ap.add_argument("--meta-json", default=None, help="override method_metadata.json content")
    ap.add_argument("--knn-bank", type=int, default=100000)
    ap.add_argument("--knn-k", type=int, default=16)
    ap.add_argument("--knn-cache", default=None)
    args = ap.parse_args()

    if args.experiment == "core":
        cfg, eval_seed, exp = ArticulatedConfig(flow_scale=0.20), 9000, "synthetic_articulated_core"
    else:
        cfg, eval_seed, exp = ArticulatedConfig(flow_scale=0.30), 9500, "synthetic_articulated_large_motion"
    gen = torch.Generator().manual_seed(0)
    samples = [make_sample(eval_seed + i, cfg) for i in range(args.eval_n)]

    meta = {"method_name": args.method_name, "uses_gmm": False, "components": 0}
    if args.mode == "shortcut_oracle":
        pred, std, seg = mode_oracle(samples, cfg, gen)
        meta = {"method_name": args.method_name, "uses_gmm": True, "components": 1}
    elif args.mode == "shortcut_rule":
        pred, std, seg = mode_rule(samples, cfg, gen)
        meta = {"method_name": args.method_name, "uses_gmm": True, "components": 2}
    elif args.mode == "shortcut_zero_const":
        pred, std, seg = mode_zero_const(samples, cfg, gen)
    elif args.mode == "shortcut_zero_copy":
        pred, std, seg = mode_zero_copy(samples, cfg, gen)
    elif args.mode == "brute_knn":
        cache = Path(args.knn_cache) if args.knn_cache else None
        if cache is not None and cache.exists():
            bank = torch.load(cache)
        else:
            # The bank images/attenuations do not depend on flow_scale (same RNG stream),
            # so one bank serves both experiments.
            bank = knn_bank(args.knn_bank, 1_000_000, ArticulatedConfig(flow_scale=0.20))
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(bank, cache)
        pred, std, seg = mode_knn(samples, cfg, gen, bank, k=args.knn_k)
        meta = {"method_name": args.method_name, "uses_gmm": False, "components": args.knn_k}
    else:
        raise ValueError(args.mode)
    if args.meta_json:
        meta = json.loads(args.meta_json)
    write(Path(args.out), pred, std, seg, cfg, eval_seed, args.eval_n, exp, meta)
    print(f"wrote {args.out} mode={args.mode} exp={exp}")


if __name__ == "__main__":
    main()
