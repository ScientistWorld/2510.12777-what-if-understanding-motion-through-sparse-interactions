"""Held-out test-slice scorer for saved articulated-motion predictions.

This file is deliberately self-contained relative to eval/train/. It uses the
same public artifact interface but scores the opposite half of each saved
prediction tensor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Iterable

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))
from data.articulated import ArticulatedConfig, loader


SLICE_NAME = "test"


def _scalar(artifact: dict, key: str, default):
    value = artifact.get(key, default)
    if torch.is_tensor(value):
        return value.item()
    return value


def _load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _load_metadata(run_dir: Path) -> dict:
    return _load_json(run_dir / "method_metadata.json")


def _sanitize_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return value.strip("_") or "method"


def _infer_method_name(run_dir: Path, artifact: dict, explicit: str | None) -> str:
    if explicit:
        return explicit
    metadata = _load_metadata(run_dir)
    for key in ("score_name", "method_name", "name"):
        if metadata.get(key):
            return _sanitize_name(str(metadata[key]))
    method = str(metadata.get("method", "")).lower()
    if "nearest" in method:
        return "nearest_poke"
    if "flow_poke" in method or "fpt" in method:
        return "compact_fpt"
    if artifact.get("method_name"):
        return _sanitize_name(str(artifact["method_name"]))
    return _sanitize_name(run_dir.name)


def _infer_experiment(run_dir: Path, artifact: dict, explicit: str | None) -> str:
    if explicit:
        return explicit
    if artifact.get("experiment"):
        return str(artifact["experiment"])
    metadata = _load_metadata(run_dir)
    if metadata.get("experiment"):
        return str(metadata["experiment"])
    flow_scale = round(float(_scalar(artifact, "flow_scale", 0.20)), 2)
    if abs(flow_scale - 0.30) < 1e-6:
        return "synthetic_articulated_large_motion"
    return "synthetic_articulated_core"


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


def _slice_indices(n: int) -> torch.Tensor:
    return torch.arange(1, n, 2, dtype=torch.long)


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
    unique_values, counts = torch.unique_consecutive(sorted_score, return_counts=True)
    del unique_values
    end_ranks = torch.cumsum(counts.double(), dim=0)
    start_ranks = end_ranks - counts.double() + 1.0
    average_ranks = (start_ranks + end_ranks) / 2.0
    ranks = torch.repeat_interleave(average_ranks, counts)
    positive_rank_sum = (ranks * sorted_target).sum()
    auc = (positive_rank_sum - positives * (positives + 1.0) / 2.0) / (positives * negatives)
    return float(auc.cpu())


def evaluate(run_dir: Path) -> dict[str, float]:
    artifact = torch.load(run_dir / "predictions.pt", map_location="cpu")
    pred_all = artifact["pred_flow"].float()
    target_all, moving_all = _load_targets(artifact, pred_all)
    std_all = artifact["pred_std"].float()
    seg_score_all = artifact["seg_score"].float()

    idx = _slice_indices(pred_all.shape[0])
    pred = pred_all[idx]
    target = target_all[idx]
    moving = moving_all[idx]
    std = std_all[idx]
    seg_score = seg_score_all[idx]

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
    metadata = _load_metadata(run_dir)
    if metadata:
        metrics["distribution_components"] = float(metadata.get("components", 0))
        metrics["uses_distribution"] = 1.0 if metadata.get("uses_gmm") else 0.0
    return metrics


def _discover_runs(root: Path) -> list[Path]:
    return sorted(path.parent for path in root.glob("*/predictions.pt"))


def _candidate_index(root: Path) -> dict[tuple[str, str], Path]:
    index = {}
    for run_dir in _discover_runs(root):
        artifact = torch.load(run_dir / "predictions.pt", map_location="cpu")
        key = (_infer_experiment(run_dir, artifact, None), _infer_method_name(run_dir, artifact, None))
        index[key] = run_dir
    return index


def _expected_from_train(train_scores: Path, train_manifest: Path) -> list[dict]:
    manifest = _load_json(train_manifest)
    if manifest.get("runs"):
        return [
            {
                "experiment": item["experiment"],
                "method_name": item["method_name"],
                "run_dir": item.get("run_dir"),
            }
            for item in manifest["runs"]
        ]
    scores = _load_json(train_scores)
    expected = []
    for experiment, exp_payload in scores.get("experiments", {}).items():
        for method_name in exp_payload.get("results", {}):
            expected.append({"experiment": experiment, "method_name": method_name})
    return expected


def _record_manifest(manifest_path: Path, entries: Iterable[dict]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"slice": SLICE_NAME, "runs": sorted(entries, key=lambda x: (x["experiment"], x["method_name"]))}
    manifest_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


def score_run(
    run_dir: Path,
    scores_path: Path,
    method_name: str | None,
    experiment: str | None,
) -> tuple[str, str, dict[str, float]]:
    artifact = torch.load(run_dir / "predictions.pt", map_location="cpu")
    resolved_method = _infer_method_name(run_dir, artifact, method_name)
    resolved_experiment = _infer_experiment(run_dir, artifact, experiment)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores = _load_json(scores_path) or {"experiments": {}}
    scores.setdefault("experiments", {}).setdefault(resolved_experiment, {}).setdefault("results", {})
    result = evaluate(run_dir)
    scores["experiments"][resolved_experiment]["results"][resolved_method] = result
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    return resolved_experiment, resolved_method, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir")
    parser.add_argument("--discover-dir", default="outputs")
    parser.add_argument("--method-name")
    parser.add_argument("--experiment")
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--train-manifest", default="scoring/eval_train_runs.json")
    parser.add_argument("--manifest", default="scoring/eval_test_runs.json")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    manifest_path = Path(args.manifest)
    if args.run_dir:
        experiment, method_name, result = score_run(
            Path(args.run_dir), scores_path, args.method_name, args.experiment
        )
        _record_manifest(
            manifest_path,
            [
                {
                    "slice": SLICE_NAME,
                    "run_dir": args.run_dir,
                    "method_name": method_name,
                    "experiment": experiment,
                }
            ],
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return

    expected = _expected_from_train(Path(args.train_scores), Path(args.train_manifest))
    if not expected:
        raise FileNotFoundError(
            f"No train entries found in {args.train_manifest} or {args.train_scores}; run evaluate_train.sh first"
        )
    candidates = _candidate_index(Path(args.discover_dir))
    manifest_entries = []
    for item in expected:
        run_dir = Path(item["run_dir"]) if item.get("run_dir") else candidates.get((item["experiment"], item["method_name"]))
        if not run_dir or not (run_dir / "predictions.pt").exists():
            raise FileNotFoundError(
                f"No predictions artifact found for {item['experiment']} / {item['method_name']}"
            )
        experiment, method_name, _ = score_run(run_dir, scores_path, item["method_name"], item["experiment"])
        manifest_entries.append(
            {
                "slice": SLICE_NAME,
                "run_dir": str(run_dir),
                "method_name": method_name,
                "experiment": experiment,
            }
        )
    _record_manifest(manifest_path, manifest_entries)
    print(f"Scored {len(manifest_entries)} {SLICE_NAME} artifacts into {scores_path}")


if __name__ == "__main__":
    main()
