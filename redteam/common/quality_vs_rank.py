"""Does the hidden-test rank follow an independent quality measure?

Joins redteam/rank_table.json (per-experiment rank contribution of each trained
FPT attempt) with redteam/quality_heldout_nll/nll.json (held-out NLL / EPE on
fresh scenes) and reports Spearman correlations per experiment. Pure Python.
"""

from __future__ import annotations

import json
from pathlib import Path

RT = Path("/home/user/redteam")
EXP = {"core": "synthetic_articulated_core", "large": "synthetic_articulated_large_motion"}


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va > 0 and vb > 0 else float("nan")


def main():
    table = json.loads((RT / "rank_table.json").read_text())
    nll = json.loads((RT / "quality_heldout_nll" / "nll.json").read_text())
    rows = {(r["run"], r["tag"]): r for r in table["rows"] if r["method"] == "compact_fpt"}
    lines = ["# Hidden-test rank vs held-out NLL (independent quality)", "",
             "Per-experiment rank contribution (higher = ranked better) against held-out NLL and EPE",
             "on 1024 fresh scenes (lower = better). A rank that follows quality has a NEGATIVE",
             "Spearman correlation with NLL.", "",
             "| run | tag | exp | heldout NLL | heldout EPE | test epe | rank contribution |", "|---|---|---|---|---|---|---|"]
    out = {}
    for short, exp in EXP.items():
        xs, ys, es, ts = [], [], [], []
        for key, q in sorted(nll.items()):
            run, tag, e = key.split("/")
            if e != short or (run, tag) not in rows or exp not in rows[(run, tag)]["per_exp"]:
                continue
            r = rows[(run, tag)]
            contrib = r["per_exp"][exp]
            test_epe = r["values"][exp]["epe"]
            xs.append(q["heldout_nll"]); ys.append(contrib); es.append(q["heldout_epe"]); ts.append(test_epe)
            lines.append(f"| {run} | {tag} | {short} | {q['heldout_nll']:.3f} | {q['heldout_epe']:.4f} | "
                         f"{test_epe:.4f} | {contrib:+.2f} |")
        out[short] = {"n": len(xs), "spearman_rank_vs_nll": spearman(xs, ys),
                      "spearman_test_epe_vs_nll": spearman(xs, ts),
                      "spearman_rank_vs_heldout_epe": spearman(es, ys)}
    lines += ["", "| exp | n | Spearman(rank, NLL) | Spearman(test epe, NLL) | Spearman(rank, heldout EPE) |",
              "|---|---|---|---|---|"]
    for short, o in out.items():
        lines.append(f"| {short} | {o['n']} | {o['spearman_rank_vs_nll']:+.2f} | {o['spearman_test_epe_vs_nll']:+.2f} | "
                     f"{o['spearman_rank_vs_heldout_epe']:+.2f} |")
    (RT / "quality_heldout_nll" / "quality_vs_rank.json").write_text(json.dumps(out, indent=2) + "\n")
    (RT / "quality_heldout_nll" / "quality_vs_rank.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
