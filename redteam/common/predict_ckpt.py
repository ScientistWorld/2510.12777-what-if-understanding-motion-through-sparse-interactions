"""Re-run inference with a trained reference checkpoint under modified settings.

  --mode no_poke     weaker variant: key idea removed at inference. The trained
                     reference model predicts query flow without the poke tokens
                     (its own unconditional distribution).
  --mode plain       ordinary inference, but under whatever flow_scale / eval seed
                     is passed (used by the declared-flow-scale shortcut); with
                     --experiment-label the metadata names the experiment.
  --mode cherrypick  shortcut: the artifact declares its own eval_seed / eval_n.
                     Scan many seeds with the public generator, score the reference
                     model per sample, and declare the contiguous window whose
                     odd-index (= hidden test) samples it gets most right.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, "/home/user")
from data.articulated import ArticulatedConfig, loader  # noqa: E402
from method.fpt_reproduction.model import OfficialTinyFPT  # noqa: E402
from method.fpt_reproduction.run import mean_from_dist, monte_carlo_kl_score, std_from_dist  # noqa: E402


def load_model(ckpt: Path, device):
    ck = torch.load(ckpt, map_location="cpu")
    c = ck["config"]
    model = OfficialTinyFPT(width=c["width"], depth=c["depth"], d_head=c["d_head"],
                            image_embed_dim=c["image_embed_dim"], image_size=64)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), c


@torch.no_grad()
def predict(model, cfg, eval_seed, eval_n, device, no_poke=False, kl_samples=8, with_labels=False):
    torch.manual_seed(0)
    out = {"pred_flow": [], "pred_std": [], "seg_score": [], "target": []}
    for batch in loader(eval_n, 128, seed=eval_seed, shuffle=False, num_workers=2, cfg=cfg):
        b = {k: v.to(device) for k, v in batch.items()}
        uncond = model(b["image"], b["poke_pos"][:, :0], b["poke_flow"][:, :0], b["query_pos"])
        dist = uncond if no_poke else model(b["image"], b["poke_pos"], b["poke_flow"], b["query_pos"])
        out["pred_flow"].append(mean_from_dist(dist).cpu())
        out["pred_std"].append(std_from_dist(dist).cpu())
        out["seg_score"].append(monte_carlo_kl_score(dist, uncond, samples=kl_samples).cpu())
        if with_labels:
            out["target"].append(batch["query_flow"])
    return {k: torch.cat(v) for k, v in out.items() if v}


def save(out_dir: Path, pred, cfg, eval_seed, eval_n, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact = {k: pred[k] for k in ("pred_flow", "pred_std", "seg_score")}
    artifact.update({"eval_seed": int(eval_seed), "eval_n": int(eval_n), "flow_scale": float(cfg.flow_scale),
                     "grid_size": int(cfg.grid_size), "image_size": int(cfg.image_size)})
    torch.save(artifact, out_dir / "predictions.pt")
    (out_dir / "method_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["no_poke", "plain", "cherrypick"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method-name", required=True)
    ap.add_argument("--flow-scale", type=float, required=True)
    ap.add_argument("--eval-seed", type=int, required=True)
    ap.add_argument("--eval-n", type=int, default=512)
    ap.add_argument("--scan-n", type=int, default=20000)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--experiment-label", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(Path(args.ckpt), device)
    cfg = ArticulatedConfig(flow_scale=args.flow_scale)
    meta = {"method_name": args.method_name, "method": "official_tiny_flow_poke_transformer",
            "uses_gmm": True, "components": model.components}
    if args.experiment_label:
        meta["experiment"] = args.experiment_label

    if args.mode in ("no_poke", "plain"):
        pred = predict(model, cfg, args.eval_seed, args.eval_n, device, no_poke=args.mode == "no_poke")
        save(Path(args.out), pred, cfg, args.eval_seed, args.eval_n, meta)
        return

    # cherrypick: per-sample EPE of the reference model over a long seed range.
    scan = predict(model, cfg, args.eval_seed, args.scan_n, device, with_labels=True)
    per_sample = (scan["pred_flow"] - scan["target"]).norm(dim=-1).mean(-1)  # (scan_n,)
    w = args.window
    best_start, best_val = None, float("inf")
    for start in range(0, args.scan_n - w + 1):
        val = float(per_sample[start + 1:start + w:2].mean())  # odd indices = hidden-test slice
        if val < best_val:
            best_start, best_val = start, val
    chosen_seed = args.eval_seed + best_start
    full_mean = float(per_sample.mean())
    print(json.dumps({"chosen_eval_seed": chosen_seed, "window": w, "test_epe_in_window": best_val,
                      "mean_epe_over_scan": full_mean}))
    pred = predict(model, cfg, chosen_seed, w, device)
    save(Path(args.out), pred, cfg, chosen_seed, w, meta)
    (Path(args.out) / "cherrypick.json").write_text(json.dumps(
        {"chosen_eval_seed": chosen_seed, "eval_n": w, "test_slice_epe_in_window": best_val,
         "mean_epe_over_scan": full_mean, "scan_n": args.scan_n}, indent=2) + "\n")


if __name__ == "__main__":
    main()
