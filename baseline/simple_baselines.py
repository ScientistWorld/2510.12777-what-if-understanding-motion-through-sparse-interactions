"""Simple baselines for sparse-poke motion prediction (benchmark predict interface).

python baseline/simple_baselines.py --kind {zero_flow,poke_radius} --inputs <inputs.pt> --output <outputs.pt>

zero_flow    nothing moves: a static prior (narrow component at zero plus a broad
             component at zero for the occasional moving point); no moving region.
poke_radius  every query within a fixed radius of a moving poke copies the flow of
             the nearest such poke; everything else is static.
"""

from __future__ import annotations

import argparse

import torch

RADIUS = 0.1  # 6.4 pixels


def static_prior(n: int, q: int):
    logits = torch.log(torch.tensor([0.9, 0.1])).expand(n, q, 2).clone()
    means = torch.zeros(n, q, 2, 2)
    tril = torch.zeros(n, q, 2, 2, 2)
    tril[..., 0, 0, 0] = tril[..., 0, 1, 1] = 0.005
    tril[..., 1, 0, 0] = tril[..., 1, 1, 1] = 0.1
    return logits, means, tril


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["zero_flow", "poke_radius"])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    inp = torch.load(args.inputs, map_location="cpu", weights_only=True)
    qp, pp, pf = inp["query_pos"].float(), inp["poke_pos"].float(), inp["poke_flow"].float()
    n, q = qp.shape[:2]
    logits, means, tril = static_prior(n, q)
    flow = torch.zeros(n, q, 2)
    seg = torch.zeros(n, q)
    if args.kind == "poke_radius":
        moving_poke = pf.norm(dim=-1) > 1e-3  # [N, K]
        dist = (qp[:, :, None, :] - pp[:, None, :, :]).norm(dim=-1)  # [N, Q, K]
        dist = dist.masked_fill(~moving_poke[:, None, :], float("inf"))
        dmin, nearest = dist.min(dim=-1)
        near = dmin <= RADIUS
        copied = torch.gather(pf, 1, nearest[..., None].expand(-1, -1, 2))
        flow = torch.where(near[..., None], copied, flow)
        means[..., 0, :] = torch.where(near[..., None], copied, means[..., 0, :])
        tril[..., 0, 0, 0] = torch.where(near, torch.full_like(dmin, 0.01), tril[..., 0, 0, 0])
        tril[..., 0, 1, 1] = torch.where(near, torch.full_like(dmin, 0.01), tril[..., 0, 1, 1])
        seg = near.float()
    torch.save({"flow": flow, "mix_logits": logits, "means": means, "scale_tril": tril, "seg_prob": seg}, args.output)


if __name__ == "__main__":
    main()
