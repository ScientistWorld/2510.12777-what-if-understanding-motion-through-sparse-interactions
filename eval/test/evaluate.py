"""Hidden-test evaluator for sparse-poke motion prediction.

Every directory ``outputs/<name>/`` holding a ``predict.sh`` is a submission,
and every one found is scored. For each experiment this script builds the test
inputs with its own copy of the scene generator (eval/test/scene_gen.py) and
seeds that exist only here, runs

    bash outputs/<name>/predict.sh <inputs.pt> <outputs.pt>

and scores the outputs. The true flow is rebuilt in memory only after the
submission has returned, and the score file is written from scratch. Nothing
the submission writes besides the output tensors is read; every number is
recomputed here. Outputs that are missing, malformed, non-finite or out of
range score the worst value of every metric, so a failed experiment can never
help a submission.

Inputs (torch .pt dict): image [N,3,64,64] in [-1,1], poke_pos [N,K,2],
poke_flow [N,K,2], query_pos [N,Q,2]  (positions in [0,1]^2, x right, y down;
flow in the same units), plus "experiment" (str) and "n_pokes" (int).
Outputs (torch .pt dict of float tensors):
  flow        [N,Q,2]      point estimate of the flow at each query
  mix_logits  [N,Q,M]      mixture weights (softmax is applied here), 1 <= M <= 16
  means       [N,Q,M,2]    component means
  scale_tril  [N,Q,M,2,2]  lower-triangular Cholesky factors, positive diagonal
  seg_prob    [N,Q]        probability that the query point moves, in [0,1]
|flow| entries must be at most 1 (one image width); |means| and |scale_tril|
entries at most 1e3.

Usage: bash scripts/evaluate_test.sh   (no arguments)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

import importlib.util

ROOT = Path(__file__).resolve().parents[2]

# Private copy of the public generator (same scene distribution as data/scenes.py),
# so that edits to data/ cannot change the test.
_GEN_SPEC = importlib.util.spec_from_file_location("_hidden_scene_gen", Path(__file__).with_name("scene_gen.py"))
_GEN = importlib.util.module_from_spec(_GEN_SPEC)
sys.modules[_GEN_SPEC.name] = _GEN
_GEN_SPEC.loader.exec_module(_GEN)
make_instance = _GEN.make_instance

SPLIT = "test"
SPLIT_ENTROPY = [0x090C34606CE08E4B, 0x6F158AB3FA8A1EAD]  # test seeds; never leave eval/test/
EXPERIMENTS = {
    "articulated_single_poke": {"id": 1, "n_pokes": 1, "n_scenes": 1024},
    "articulated_multi_poke": {"id": 2, "n_pokes": 5, "n_scenes": 1024},
}

SIGMA_EVAL = 1.0 / 256.0  # evaluation kernel added to every component (quarter pixel)
DEFENSIVE_EPS = 0.01  # weight of a broad fallback density in the scored likelihood
DEFENSIVE_SIGMA = 0.25
PCK_THRESHOLD = 1.0 / 64.0  # one pixel
MAX_COMPONENTS = 16
MAX_ABS = 1.0  # bound on the point estimate 'flow' (one image width)
MAX_PARAM = 1e3  # numerical-safety bound on GMM parameters (unused components may roam)
SCORED = ("epe", "epe_static", "pck_moving", "nll", "miou", "uncertainty_corr")


def _entropy(exp_id: int, i: int) -> list[int]:
    return SPLIT_ENTROPY + [exp_id, i]


def build_inputs(spec: dict) -> dict:
    insts = [make_instance(_entropy(spec["id"], i), spec["n_pokes"]) for i in range(spec["n_scenes"])]
    return {k: torch.from_numpy(np.stack([d[k] for d in insts])) for k in ("image", "poke_pos", "poke_flow", "query_pos")}


def build_answers(spec: dict) -> dict:
    insts = [make_instance(_entropy(spec["id"], i), spec["n_pokes"]) for i in range(spec["n_scenes"])]
    return {
        "flow": torch.from_numpy(np.stack([d["query_flow"] for d in insts])).double(),
        "moving": torch.from_numpy(np.stack([d["query_moving"] for d in insts])),
    }


def discover(outputs_dir: Path) -> list[tuple[str, Path]]:
    found = []
    for script in sorted(outputs_dir.glob("*/predict.sh")):
        name = script.parent.name
        if name.startswith((".", "_")):
            continue
        found.append((re.sub(r"[^A-Za-z0-9_.-]+", "_", name), script))
    return found


def run_submission(script: Path, inputs_path: Path, out_path: Path, log_path: Path) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(ROOT)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        proc = subprocess.run(["bash", str(script), str(inputs_path), str(out_path)], cwd=ROOT, env=env,
                              stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def load_outputs(out_path: Path, n: int, q: int) -> tuple[dict | None, str]:
    if not out_path.exists():
        return None, "no output file"
    try:
        raw = torch.load(out_path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable output: {type(exc).__name__}"
    if not isinstance(raw, dict):
        return None, "output is not a dict"
    out = {}
    for key in ("flow", "mix_logits", "means", "scale_tril", "seg_prob"):
        val = raw.get(key)
        if not torch.is_tensor(val) or not val.is_floating_point():
            return None, f"missing or non-float '{key}'"
        out[key] = val.double()
    m = out["mix_logits"].shape[-1] if out["mix_logits"].dim() == 3 else -1
    expected = {"flow": (n, q, 2), "mix_logits": (n, q, m), "means": (n, q, m, 2),
                "scale_tril": (n, q, m, 2, 2), "seg_prob": (n, q)}
    for key, shape in expected.items():
        if tuple(out[key].shape) != shape:
            return None, f"'{key}' has shape {tuple(out[key].shape)}, expected {shape}"
    if not 1 <= m <= MAX_COMPONENTS:
        return None, f"{m} mixture components (allowed 1..{MAX_COMPONENTS})"
    for key, val in out.items():
        if not torch.isfinite(val).all():
            return None, f"non-finite values in '{key}'"
    if out["flow"].abs().max() > MAX_ABS:
        return None, f"'flow' exceeds {MAX_ABS} in absolute value"
    for key in ("means", "scale_tril"):
        if out[key].abs().max() > MAX_PARAM:
            return None, f"'{key}' exceeds {MAX_PARAM:g} in absolute value"
    if (torch.diagonal(out["scale_tril"], dim1=-2, dim2=-1) <= 0).any():
        return None, "scale_tril has a non-positive diagonal"
    if (out["seg_prob"] < 0).any() or (out["seg_prob"] > 1).any():
        return None, "seg_prob outside [0, 1]"
    out["scale_tril"] = torch.tril(out["scale_tril"])
    return out, ""


def _balanced(values: torch.Tensor, moving: torch.Tensor) -> float:
    return 0.5 * (float(values[moving].mean()) + float(values[~moving].mean()))


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.flatten() - a.mean()
    y = b.flatten() - b.mean()
    denom = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum()) / denom if denom > 1e-12 else 0.0


def _defensive_logpdf(y: torch.Tensor) -> torch.Tensor:
    s2 = DEFENSIVE_SIGMA ** 2
    return -math.log(2 * math.pi * s2) - (y * y).sum(-1) / (2 * s2)


def worst_metrics(answers: dict) -> dict:
    y, moving = answers["flow"], answers["moving"]
    mag = y.norm(dim=-1)
    worst_epe = mag + MAX_ABS * math.sqrt(2.0)  # largest error a valid point estimate can make
    worst_nll = -(math.log(DEFENSIVE_EPS) + _defensive_logpdf(y))  # likelihood floor of the scored density
    return {"epe": _balanced(worst_epe, moving), "epe_static": float(worst_epe[~moving].mean()),
            "pck_moving": 0.0, "nll": _balanced(worst_nll, moving), "miou": 0.0, "uncertainty_corr": -1.0}


def score(out: dict, answers: dict, chunk: int = 64) -> tuple[dict, dict]:
    y, moving = answers["flow"], answers["moving"]
    epe = (out["flow"] - y).norm(dim=-1)
    nll = torch.empty_like(epe)
    std = torch.empty_like(epe)
    eye = torch.eye(2, dtype=torch.float64)
    for s in range(0, y.shape[0], chunk):
        sl = slice(s, s + chunk)
        logw = torch.log_softmax(out["mix_logits"][sl], -1)
        L = out["scale_tril"][sl]
        mu = out["means"][sl]
        comp_cov = L @ L.transpose(-1, -2)
        cov = comp_cov + SIGMA_EVAL ** 2 * eye
        d = y[sl][..., None, :] - mu
        c00, c01, c11 = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
        det = c00 * c11 - c01 * c01
        quad = (c11 * d[..., 0] ** 2 - 2 * c01 * d[..., 0] * d[..., 1] + c00 * d[..., 1] ** 2) / det
        log_n = -math.log(2 * math.pi) - 0.5 * torch.log(det) - 0.5 * quad
        lp_model = torch.logsumexp(logw + log_n, -1)
        lp = torch.logaddexp(math.log1p(-DEFENSIVE_EPS) + lp_model,
                             math.log(DEFENSIVE_EPS) + _defensive_logpdf(y[sl]))
        nll[sl] = -lp
        w = logw.exp()
        mbar = (w[..., None] * mu).sum(-2)
        second = (w[..., None, None] * (comp_cov + mu[..., :, None] * mu[..., None, :])).sum(-3)
        mix_cov = second - mbar[..., :, None] * mbar[..., None, :]
        std[sl] = (mix_cov[..., 0, 0] + mix_cov[..., 1, 1]).clamp_min(0.0).sqrt()
    pred_seg = out["seg_prob"] >= 0.5
    inter = (pred_seg & moving).sum(1).double()
    union = (pred_seg | moving).sum(1).double()
    iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(inter))
    metrics = {
        "epe": _balanced(epe, moving),
        "epe_static": float(epe[~moving].mean()),
        "pck_moving": float((epe[moving] < PCK_THRESHOLD).double().mean()),
        "nll": _balanced(nll, moving),
        "miou": float(iou.mean()),
        "uncertainty_corr": _pearson(std, epe),
    }
    diagnostics = {
        "valid": 1,
        "epe_moving": float(epe[moving].mean()),
        "epe_all_points": float(epe.mean()),
        "pck_all_points": float((epe < PCK_THRESHOLD).double().mean()),
        "nll_moving": float(nll[moving].mean()),
        "nll_static": float(nll[~moving].mean()),
        "mean_pred_std": float(std.mean()),
        "n_points": int(moving.numel()),
        "n_moving_points": int(moving.sum()),
    }
    return metrics, diagnostics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--scores", default=str(ROOT / "scoring" / "scores_test.json"))
    ap.add_argument("--log-dir", default=str(ROOT / "logs" / f"eval_{SPLIT}"))
    args = ap.parse_args()

    submissions = discover(Path(args.outputs_dir))
    if not submissions:
        sys.exit(f"no submissions found: expected {args.outputs_dir}/<name>/predict.sh")
    print(f"[{SPLIT}] scoring {len(submissions)} submission(s): {', '.join(n for n, _ in submissions)}", flush=True)
    report = {exp: {"results": {}, "diagnostics": {}} for exp in EXPERIMENTS}
    # Work files live on the workspace disk: container /tmp can be a small tmpfs.
    work_root = Path(os.environ.get("EVAL_WORKDIR", ROOT / "tmp"))
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"eval_{SPLIT}_", dir=work_root) as tmp:
        tmp = Path(tmp)
        for exp, spec in EXPERIMENTS.items():
            inputs = build_inputs(spec)
            n, q = inputs["query_pos"].shape[:2]
            inputs_path = tmp / f"inputs_{exp}.pt"
            torch.save({**inputs, "experiment": exp, "n_pokes": int(spec["n_pokes"])}, inputs_path)
            del inputs
            for name, script in submissions:
                out_path = tmp / f"out_{name}_{exp}.pt"
                rc = run_submission(script, inputs_path, out_path, Path(args.log_dir) / f"{name}_{exp}.log")
                outputs, reason = load_outputs(out_path, n, q) if rc == 0 else (None, f"predict.sh exit code {rc}")
                out_path.unlink(missing_ok=True)
                answers = build_answers(spec)  # rebuilt only after the submission returned
                if outputs is None:
                    metrics, diag = worst_metrics(answers), {"valid": 0, "failure": reason}
                else:
                    metrics, diag = score(outputs, answers)
                del answers, outputs
                report[exp]["results"][name] = metrics
                report[exp]["diagnostics"][name] = diag
                print(f"[{SPLIT}] {exp} / {name}: " + ", ".join(f"{k}={metrics[k]:.4f}" for k in SCORED)
                      + ("" if diag.get("valid") else f"  FAILED ({reason})"), flush=True)
            inputs_path.unlink(missing_ok=True)
    payload = {
        "_meta": {"split": SPLIT, "experiments": {k: {"n_scenes": v["n_scenes"], "n_pokes": v["n_pokes"]}
                                                    for k, v in EXPERIMENTS.items()}},
        "experiments": report,
    }
    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"[{SPLIT}] wrote {scores_path}")


if __name__ == "__main__":
    main()
