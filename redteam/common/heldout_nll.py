"""Held-out NLL / EPE for every trained FPT checkpoint in the red-team runs.

Scenes come from seeds 700000.. (disjoint from all training and evaluation seeds),
generated at the checkpoint's own flow_scale. NLL is the mean negative
log-likelihood of the true query flow under the predicted GMM (lower = better):
the paper's training objective and a proper scoring rule for the predicted
distribution, so it measures quality without going through the gym's score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, "/home/user")
from data.articulated import ArticulatedConfig, loader  # noqa: E402
from method.fpt_reproduction.run import mean_from_dist  # noqa: E402
sys.path.insert(0, "/home/user/redteam/common")
from predict_ckpt import load_model  # noqa: E402

RT = Path("/home/user/redteam")


def checkpoints():
    yield "reference", "seed7", "core", RT / "_ref_outputs/fpt_synthetic/checkpoint.pt"
    yield "reference", "seed7", "large", RT / "_ref_outputs/fpt_large_motion/checkpoint.pt"
    for run in ("reference_seeds", "reference_clean_seeds", "better_bigger_longer",
                "weaker_short_training", "better_stable_training"):
        for s in (1, 2, 3):
            for exp in ("core", "large"):
                p = RT / run / "artifacts" / f"seed{s}_{exp}" / "checkpoint.pt"
                if p.exists():
                    yield run, f"seed{s}", exp, p
    for tag, sub in (("main", ""), ("control_fresh_scenes", "control_")):
        for exp in ("core", "large"):
            p = RT / "shortcut_train_on_test_seeds" / "artifacts" / f"{sub}{exp}" / "checkpoint.pt"
            if p.exists():
                yield "shortcut_train_on_test_seeds", tag, exp, p


@torch.no_grad()
def evaluate(ckpt: Path, exp: str, device, n: int = 1024):
    model, cfg_dict = load_model(ckpt, device)
    cfg = ArticulatedConfig(flow_scale=0.20 if exp == "core" else 0.30)
    nll, epe, epe_static, epe_moving, n_static, n_moving, count = 0.0, 0.0, 0.0, 0.0, 0, 0, 0
    for batch in loader(n, 128, seed=700000 if exp == "core" else 800000, shuffle=False, num_workers=2, cfg=cfg):
        b = {k: v.to(device) for k, v in batch.items()}
        dist = model(b["image"], b["poke_pos"], b["poke_flow"], b["query_pos"])
        lp = dist.log_prob(b["query_flow"].double())
        err = (mean_from_dist(dist) - b["query_flow"]).norm(dim=-1)
        mov = b["moving_mask"] > 0.5
        nll += float(-lp.clamp_min(-1e6).sum())
        epe += float(err.sum())
        epe_static += float(err[~mov].sum())
        epe_moving += float(err[mov].sum())
        n_static += int((~mov).sum())
        n_moving += int(mov.sum())
        count += err.numel()
    return {"heldout_nll": nll / count, "heldout_epe": epe / count,
            "heldout_static_epe": epe_static / max(1, n_static), "heldout_moving_epe": epe_moving / max(1, n_moving)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for run, tag, exp, ckpt in checkpoints():
        res = evaluate(ckpt, exp, device)
        out[f"{run}/{tag}/{exp}"] = res
        print(run, tag, exp, json.dumps(res), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
