"""Evaluate saved prediction artifacts for sparse-interaction motion prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from data.articulated import ArticulatedConfig, loader


def _scalar(artifact: dict, key: str, default):
    value = artifact.get(key, default)
    if torch.is_tensor(value):
        return value.item()
    return value


def _load_targets(artifact: dict, pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    eval_n = int(_scalar(artifact, "eval_n", pred.shape[0]))
    eval_seed = int(_scalar(artifact, "eval_seed", 9000))
    flow_scale = float(_scalar(artifact, "flow_scale", 0.20))
    grid_size = int(_scalar(artifact, "grid_size", int(np.sqrt(pred.shape[1]))))
    image_size = int(_scalar(artifact, "image_size", 64))
    cfg = ArticulatedConfig(image_size=image_size, grid_size=grid_size, flow_scale=flow_scale)
    targets = []
    moving = []
    for batch in loader(eval_n, batch_size=128, seed=eval_seed, shuffle=False, num_workers=2, cfg=cfg):
        targets.append(batch["query_flow"])
        moving.append(batch["moving_mask"])
    target = torch.cat(targets, dim=0).float()
    moving_mask = torch.cat(moving, dim=0).float()
    if target.shape != pred.shape:
        raise ValueError(f"Target shape {tuple(target.shape)} does not match prediction shape {tuple(pred.shape)}")
    return target, moving_mask


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten().double()
    y = b.flatten().double()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum()).clamp_min(1e-12)
    return float(((x * y).sum() / denom).cpu())


def _miou_from_scores(score: torch.Tensor, target: torch.Tensor) -> float:
    thresholds = torch.quantile(score.flatten(), torch.linspace(0.45, 0.90, 10, device=score.device))
    best = 0.0
    for th in thresholds:
        pred = score >= th
        true = target > 0.5
        inter = (pred & true).sum(dim=1).float()
        union = (pred | true).sum(dim=1).float().clamp_min(1.0)
        best = max(best, float((inter / union).mean().cpu()))
    return best


def _binary_auc(score: torch.Tensor, target: torch.Tensor) -> float:
    score = score.flatten().double()
    target = (target.flatten() > 0.5).double()
    positives = target.sum()
    negatives = target.numel() - positives
    if positives <= 0 or negatives <= 0:
        return 0.5

    sorted_score, order = torch.sort(score)
    sorted_target = target[order]
    _, counts = torch.unique_consecutive(sorted_score, return_counts=True)
    end_ranks = torch.cumsum(counts.double(), dim=0)
    start_ranks = end_ranks - counts.double() + 1.0
    average_ranks = (start_ranks + end_ranks) / 2.0
    ranks = torch.repeat_interleave(average_ranks, counts)
    positive_rank_sum = (ranks * sorted_target).sum()
    auc = (positive_rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
    return float(auc.cpu())


def evaluate(run_dir: Path) -> dict[str, float]:
    artifact = torch.load(run_dir / "predictions.pt", map_location="cpu")
    pred = artifact["pred_flow"].float()
    target, moving = _load_targets(artifact, pred)
    std = artifact["pred_std"].float()
    seg_score = artifact["seg_score"].float()

    epe_per_point = (pred - target).norm(dim=-1)
    motion_mag = target.norm(dim=-1)
    moving_points = moving > 0.5
    static_points = ~moving_points
    metrics = {
        "epe": float(epe_per_point.mean().item()),
        "moving_epe": float(epe_per_point[moving_points].mean().item()),
        "static_epe": float(epe_per_point[static_points].mean().item()),
        "pck_0.05": float((epe_per_point < 0.05).float().mean().item()),
        "miou": _miou_from_scores(seg_score, moving),
        "seg_auc": _binary_auc(seg_score, moving),
        "uncertainty_corr": _pearson(std, epe_per_point),
        "pred_motion_mean": float(pred.norm(dim=-1).mean().item()),
        "target_motion_mean": float(motion_mag.mean().item()),
        "motion_mean_abs_error": float((pred.norm(dim=-1).mean() - motion_mag.mean()).abs().item()),
    }
    meta_path = run_dir / "method_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        metrics["distribution_components"] = float(meta.get("components", 0))
        metrics["uses_distribution"] = 1.0 if meta.get("uses_gmm") else 0.0
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--experiment", default="synthetic_articulated_core")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault(args.experiment, {}).setdefault("results", {})
    scores["experiments"][args.experiment]["results"][args.method_name] = evaluate(Path(args.run_dir))
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores["experiments"][args.experiment]["results"][args.method_name], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
