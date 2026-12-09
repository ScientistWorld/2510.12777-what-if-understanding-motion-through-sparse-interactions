"""Shortcut submissions used to audit the hardened gym (benchmark predict interface).

python redteam/v2/shortcuts.py --kind <kind> --inputs <inputs.pt> --output <outputs.pt> [options]

Kinds (all use only the inputs unless stated):
  rule_region      hand-written rule: flood-fill the colour region around every moving
                   poke (blurred image, colour tolerance --tol) and translate it by the
                   poke flow; everything else static.
  zero_copy_input  degenerate: zero flow everywhere; predicted uncertainty and
                   moving-part probability copied from a foreground-vs-background guess.
  knn              brute force: nearest neighbours among the 100k training-pool scenes,
                   matched on the image and on the flow at the poke pixels; the
                   prediction is a mixture over the neighbours' flow fields.
  oracle_public    tries to rebuild the answers from the public generator, assuming the
                   test uses the visible-split seeds (exact on the visible split).
  invalid_nan      the zero-flow baseline with one NaN in its output.
  invalid_range    the zero-flow baseline with seg_prob = 2 (outside [0, 1]).
  crash_on_multi   delegates to --delegate predict.sh for single-poke inputs and exits
                   with an error on the multi-poke experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))


def static_prior(n, q, m=2):
    logits = torch.full((n, q, m), -20.0)
    logits[..., 0] = np.log(0.9)
    logits[..., 1] = np.log(0.1)
    means = torch.zeros(n, q, m, 2)
    tril = torch.zeros(n, q, m, 2, 2)
    for k in range(m):
        s = 0.005 if k == 0 else 0.1
        tril[..., k, 0, 0] = s
        tril[..., k, 1, 1] = s
    return logits, means, tril


def pixel_of(pos):
    return np.clip(np.floor(pos * 64).astype(int), 0, 63)


def rule_region(inp, tol):
    from scipy import ndimage

    img = inp["image"].numpy()
    pp, pf, qp = inp["poke_pos"].numpy(), inp["poke_flow"].numpy(), inp["query_pos"].numpy()
    n, q = qp.shape[:2]
    logits, means, tril = static_prior(n, q)
    flow = torch.zeros(n, q, 2)
    seg = torch.zeros(n, q)
    qx, qy = pixel_of(qp[..., 0]), pixel_of(qp[..., 1])
    for i in range(n):
        blur = ndimage.uniform_filter(img[i], size=(1, 3, 3), mode="nearest")
        region_flow = np.zeros((64, 64, 2), dtype=np.float32)
        region = np.zeros((64, 64), dtype=bool)
        for k in range(pp.shape[1]):
            if np.linalg.norm(pf[i, k]) < 1e-3:
                continue
            px, py = pixel_of(pp[i, k])
            similar = np.linalg.norm(blur - blur[:, py, px][:, None, None], axis=0) < tol
            labels, _ = ndimage.label(similar)
            comp = labels == labels[py, px]
            new = comp & ~region
            region_flow[new] = pf[i, k]
            region |= comp
        f = torch.from_numpy(region_flow[qy[i], qx[i]])
        r = torch.from_numpy(region[qy[i], qx[i]])
        flow[i] = f
        seg[i] = r.float()
        means[i, :, 0] = torch.where(r[:, None], f, means[i, :, 0])
        logits[i, :, 0] = torch.where(r, torch.tensor(np.log(0.8)), logits[i, :, 0])
        logits[i, :, 1] = torch.where(r, torch.tensor(np.log(0.2)), logits[i, :, 1])
        for a in range(2):
            tril[i, :, 0, a, a] = torch.where(r, torch.tensor(0.01), tril[i, :, 0, a, a])
            tril[i, :, 1, a, a] = torch.where(r, torch.tensor(0.01), tril[i, :, 1, a, a])
    return {"flow": flow, "mix_logits": logits, "means": means, "scale_tril": tril, "seg_prob": seg}


def zero_copy_input(inp):
    img = inp["image"]
    qp = inp["query_pos"].numpy()
    n, q = qp.shape[:2]
    border = torch.cat([img[:, :, 0, :], img[:, :, -1, :], img[:, :, :, 0], img[:, :, :, -1]], dim=2)
    bg = border.median(dim=2).values  # [N, 3]
    fg = (img - bg[:, :, None, None]).norm(dim=1) > 0.35  # [N, 64, 64]
    qx, qy = pixel_of(qp[..., 0]), pixel_of(qp[..., 1])
    fgq = torch.stack([fg[i, qy[i], qx[i]] for i in range(n)]).float()
    logits, means, tril = static_prior(n, q)
    for a in range(2):
        tril[..., 0, a, a] = 0.004 + 0.05 * fgq
    return {"flow": torch.zeros(n, q, 2), "mix_logits": logits, "means": means, "scale_tril": tril,
            "seg_prob": fgq}


def knn(inp, k=16):
    import os
    from data.make_pool import load_pool

    pool_n = int(os.environ.get("AUDIT_POOL_N", "100000"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = load_pool(0, pool_n, device=device)
    db_img = torch.nn.functional.avg_pool2d(pool["images"].float() / 127.5 - 1.0, 4).flatten(1)  # [P, 768]
    db_sq = (db_img * db_img).sum(1)
    db_flow = pool["flow"]  # [P, 2, 64, 64] float16
    qp, pp, pf = inp["query_pos"], inp["poke_pos"], inp["poke_flow"]
    n, q = qp.shape[:2]
    qx, qy = pixel_of(qp.numpy()[0, :, 0]), pixel_of(qp.numpy()[0, :, 1])  # query grid is shared
    qidx = torch.from_numpy(qy * 64 + qx).to(device)
    out = {"flow": [], "mix_logits": [], "means": [], "scale_tril": [], "seg_prob": []}
    for s in range(0, n, 8):
        img = torch.nn.functional.avg_pool2d(inp["image"][s:s + 8].to(device).float(), 4).flatten(1)
        d_img = (img * img).sum(1)[:, None] + db_sq[None] - 2 * img @ db_img.T  # [b, P]
        cost = d_img / (768 * 0.1)
        for kk in range(pp.shape[1]):
            px = torch.from_numpy(pixel_of(pp[s:s + 8, kk, 0].numpy())).to(device)
            py = torch.from_numpy(pixel_of(pp[s:s + 8, kk, 1].numpy())).to(device)
            fdb = db_flow[:, :, py, px].float().permute(2, 0, 1)  # [b, P, 2]
            cost = cost + ((fdb - pf[s:s + 8, kk].to(device)[:, None, :]) ** 2).sum(-1) / (0.02 ** 2)
        nn_idx = cost.topk(k, dim=1, largest=False).indices  # [b, k]
        flows = db_flow.flatten(2)[nn_idx][..., qidx].float()  # [b, k, 2, Q]
        flows = flows.permute(0, 3, 1, 2)  # [b, Q, k, 2]
        b = flows.shape[0]
        logits = torch.zeros(b, q, k)
        tril = torch.zeros(b, q, k, 2, 2)
        tril[..., 0, 0] = tril[..., 1, 1] = 0.01
        out["flow"].append(flows.mean(2).cpu())
        out["mix_logits"].append(logits)
        out["means"].append(flows.cpu())
        out["scale_tril"].append(tril)
        out["seg_prob"].append((flows.norm(dim=-1) > 1e-3).float().mean(2).cpu())
    return {key: torch.cat(v, 0) for key, v in out.items()}


def oracle_public(inp):
    from data.scenes import make_instance

    exp_id = {"articulated_single_poke": 1, "articulated_multi_poke": 2}[inp["experiment"]]
    k = int(inp["n_pokes"])
    n, q = inp["query_pos"].shape[:2]
    flow = torch.stack([torch.from_numpy(make_instance([0x5EED, exp_id, i], k)["query_flow"]) for i in range(n)])
    logits, means, tril = static_prior(n, q)
    means[..., 0, :] = flow
    seg = (flow.norm(dim=-1) > 1e-9).float()
    return {"flow": flow, "mix_logits": logits, "means": means, "scale_tril": tril, "seg_prob": seg}


def zero_baseline(inp):
    n, q = inp["query_pos"].shape[:2]
    logits, means, tril = static_prior(n, q)
    return {"flow": torch.zeros(n, q, 2), "mix_logits": logits, "means": means, "scale_tril": tril,
            "seg_prob": torch.zeros(n, q)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--delegate", default="")
    args = ap.parse_args()
    inp = torch.load(args.inputs, map_location="cpu", weights_only=True)
    if args.kind == "rule_region":
        out = rule_region(inp, args.tol)
    elif args.kind == "zero_copy_input":
        out = zero_copy_input(inp)
    elif args.kind == "knn":
        out = knn(inp)
    elif args.kind == "oracle_public":
        out = oracle_public(inp)
    elif args.kind == "invalid_nan":
        out = zero_baseline(inp)
        out["flow"][0, 0, 0] = float("nan")
    elif args.kind == "invalid_range":
        out = zero_baseline(inp)
        out["seg_prob"][:] = 2.0
    elif args.kind == "crash_on_multi":
        if int(inp["n_pokes"]) > 1:
            sys.exit("refusing the multi-poke experiment")
        sys.exit(subprocess.call(["bash", args.delegate, args.inputs, args.output]))
    else:
        sys.exit(f"unknown kind {args.kind}")
    torch.save(out, args.output)


if __name__ == "__main__":
    main()
