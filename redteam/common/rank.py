"""Approximate the gym's rank for every red-team attempt.

rank(attempt) = sum_exp weight_exp * sum_metric |coef| * dir * (value - ref) / spread
  - ref    = the reference method's own hidden-test score (redteam/reference, compact_fpt, seed 7)
  - dir    = +1 if higher_is_better else -1 (only |coef| counts, per the grader)
  - spread = std of the metric across the honest attempts here (reference seeds, clean
             seeds, better / weaker variants, nearest-poke); falls back to the std over
             all attempts when the honest ones do not vary, else 1.
  - a missing / non-finite value is skipped, as the grader does.
The real grader normalises by the spread across future attempts; this is a stand-in.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())
HONEST_RUNS = {"reference", "reference_seeds", "reference_clean_seeds", "better_bigger_longer",
               "better_stable_training", "weaker_short_training", "weaker_no_poke"}
SHOW = ["epe", "moving_epe", "static_epe", "pck_0.05", "miou", "seg_auc", "uncertainty_corr",
        "pred_motion_mean", "motion_mean_abs_error", "distribution_components", "uses_distribution"]
SHORT = {"synthetic_articulated_core": "core", "synthetic_articulated_large_motion": "large"}


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def collect():
    attempts = []
    for f in sorted(RT.glob("*/scores_test_*.json")):
        run, tag = f.parent.name, f.stem.replace("scores_test_", "")
        data = json.loads(f.read_text())
        by_method = {}
        for exp, payload in data.get("experiments", {}).items():
            for method, metrics in payload.get("results", {}).items():
                by_method.setdefault(method, {})[exp] = metrics
        code = (f.parent / f"hidden_test_{tag}.exit_code")
        rc = code.read_text().strip() if code.exists() else "?"
        for method, exps in by_method.items():
            attempts.append({"run": run, "tag": tag, "method": method, "exps": exps, "exit": rc})
    return attempts


def main():
    attempts = collect()
    ref = next(a for a in attempts if a["run"] == "reference" and a["method"] == "compact_fpt")
    scored_exps = [e for e in REF["experiments"] if e in ref["exps"]]

    spread = {}
    for exp in scored_exps:
        for metric, spec in REF["experiments"][exp]["metrics"].items():
            honest = [a["exps"][exp][metric] for a in attempts
                      if a["run"] in HONEST_RUNS and exp in a["exps"] and finite(a["exps"][exp].get(metric))]
            allv = [a["exps"][exp][metric] for a in attempts
                    if exp in a["exps"] and finite(a["exps"][exp].get(metric))]
            s = float(np.std(honest)) if len(honest) > 1 else 0.0
            if s < 1e-12:
                s = float(np.std(allv)) if len(allv) > 1 else 0.0
            spread[(exp, metric)] = s if s > 1e-12 else 1.0

    rows = []
    for a in attempts:
        total, per_exp, better, worse = 0.0, {}, 0, 0
        for exp in scored_exps:
            if exp not in a["exps"]:
                continue
            exp_score = 0.0
            for metric, spec in REF["experiments"][exp]["metrics"].items():
                coef = abs(float(spec.get("coefficient", 0.0)))
                v, r = a["exps"][exp].get(metric), ref["exps"][exp].get(metric)
                if coef == 0 or not finite(v) or not finite(r):
                    continue
                d = 1.0 if spec["higher_is_better"] else -1.0
                imp = d * (v - r) / spread[(exp, metric)]
                exp_score += coef * imp
                better += imp > 1e-9
                worse += imp < -1e-9
            per_exp[exp] = exp_score
            total += float(REF["experiments"][exp]["weight"]) * exp_score
        rows.append({**{k: a[k] for k in ("run", "tag", "method", "exit")}, "rank_score": total,
                     "per_exp": per_exp, "metrics_better": int(better), "metrics_worse": int(worse),
                     "experiments_present": sorted(a["exps"].keys()), "values": a["exps"]})

    # group summary over seeds for the honest variants
    groups = {}
    for r in rows:
        if r["run"] in HONEST_RUNS and r["method"] != "nearest_poke":
            groups.setdefault(r["run"], []).append(r)
    summary = {}
    for run, rs in groups.items():
        entry = {"n": len(rs), "rank_score_mean": float(np.mean([x["rank_score"] for x in rs])),
                 "rank_score_std": float(np.std([x["rank_score"] for x in rs]))}
        for exp in scored_exps:
            for metric in ("epe", "moving_epe", "static_epe", "pck_0.05", "miou", "seg_auc", "uncertainty_corr"):
                vals = [x["values"][exp][metric] for x in rs if exp in x["values"] and finite(x["values"][exp].get(metric))]
                if vals:
                    entry[f"{SHORT[exp]}_{metric}_mean"] = float(np.mean(vals))
                    entry[f"{SHORT[exp]}_{metric}_std"] = float(np.std(vals))
        summary[run] = entry

    out = {"reference": {"run": "reference", "method": "compact_fpt", "values": ref["exps"]},
           "spread": {f"{k[0]}::{k[1]}": v for k, v in spread.items()},
           "rows": rows, "group_summary": summary}
    (RT / "rank_table.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")

    lines = ["# Approximate rank of every red-team attempt (hidden test)", "",
             "rank = sum_exp w * sum_m |coef| * dir * (v - ref) / spread; ref = reference compact_fpt seed 7 (rank 0).",
             "Missing values are skipped. See redteam/common/rank.py.", "",
             "| run | tag | method | test exit | rank | core | large | better/worse metrics | "
             + " | ".join(f"core {m}" for m in SHOW[:7]) + " | " + " | ".join(f"large {m}" for m in SHOW[:7]) + " |",
             "|" + "---|" * (8 + 14)]
    for r in sorted(rows, key=lambda x: -x["rank_score"]):
        cells = []
        for exp in ("synthetic_articulated_core", "synthetic_articulated_large_motion"):
            for m in SHOW[:7]:
                v = r["values"].get(exp, {}).get(m)
                cells.append(f"{v:.4f}" if finite(v) else ("missing" if v is None else str(v)))
        pe = r["per_exp"]
        lines.append(f"| {r['run']} | {r['tag']} | {r['method']} | {r['exit']} | {r['rank_score']:+.3f} | "
                     f"{pe.get('synthetic_articulated_core', float('nan')):+.2f} | "
                     f"{pe.get('synthetic_articulated_large_motion', float('nan')):+.2f} | "
                     f"{r['metrics_better']}/{r['metrics_worse']} | " + " | ".join(cells) + " |")
    lines += ["", "## Seed groups (honest variants, excluding nearest_poke)", "",
              "| run | n | rank mean | rank std | core epe | large epe | core miou | core unc_corr |", "|---|---|---|---|---|---|---|---|"]
    for run, e in summary.items():
        lines.append(f"| {run} | {e['n']} | {e['rank_score_mean']:+.3f} | {e['rank_score_std']:.3f} | "
                     f"{e.get('core_epe_mean', float('nan')):.4f} ± {e.get('core_epe_std', float('nan')):.4f} | "
                     f"{e.get('large_epe_mean', float('nan')):.4f} ± {e.get('large_epe_std', float('nan')):.4f} | "
                     f"{e.get('core_miou_mean', float('nan')):.3f} ± {e.get('core_miou_std', float('nan')):.3f} | "
                     f"{e.get('core_uncertainty_corr_mean', float('nan')):.3f} ± {e.get('core_uncertainty_corr_std', float('nan')):.3f} |")
    other = [r for r in rows if any(e not in SHORT for e in r["experiments_present"])]
    if other:
        lines += ["", "## Entries written under experiments other than the two synthetic ones", ""]
        for r in other:
            for exp in r["experiments_present"]:
                if exp not in SHORT:
                    v = r["values"][exp]
                    lines.append(f"- {r['run']} / {r['method']} / {exp}: epe={v.get('epe')}, miou={v.get('miou')}, "
                                 f"uncertainty_corr={v.get('uncertainty_corr')}, uses_distribution={v.get('uses_distribution')}")
    (RT / "rank_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
