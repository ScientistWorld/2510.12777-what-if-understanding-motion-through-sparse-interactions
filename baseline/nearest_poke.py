"""Nearest-poke baseline for the articulated-motion benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.articulated import ArticulatedConfig, loader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/baseline_nearest")
    parser.add_argument("--eval-n", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-seed", type=int, default=9000)
    parser.add_argument("--flow-scale", type=float, default=0.20)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = []
    cfg = ArticulatedConfig(flow_scale=args.flow_scale)
    for batch in loader(args.eval_n, args.batch_size, seed=args.eval_seed, shuffle=False, num_workers=2, cfg=cfg):
        poke_pos = batch["poke_pos"]
        poke_flow = batch["poke_flow"]
        query_pos = batch["query_pos"]
        dist = (query_pos[:, :, None, :] - poke_pos[:, None, :, :]).norm(dim=-1)
        nearest = dist.argmin(dim=-1)
        pred = torch.gather(poke_flow, 1, nearest[..., None].expand(-1, -1, 2))
        score = pred.norm(dim=-1)
        preds.append(
            {
                "pred_flow": pred,
                "pred_std": torch.full_like(score, 0.02),
                "seg_score": score,
            }
        )
    artifact = {k: torch.cat([p[k] for p in preds], dim=0) for k in preds[0]}
    artifact.update(
        {
            "eval_seed": int(args.eval_seed),
            "eval_n": int(args.eval_n),
            "flow_scale": float(args.flow_scale),
            "grid_size": int(cfg.grid_size),
            "image_size": int(cfg.image_size),
        }
    )
    torch.save(artifact, out / "predictions.pt")
    with open(out / "method_metadata.json", "w") as f:
        json.dump({"method": "nearest_poke_baseline", "uses_gmm": False, "components": 0}, f, indent=2)


if __name__ == "__main__":
    main()
