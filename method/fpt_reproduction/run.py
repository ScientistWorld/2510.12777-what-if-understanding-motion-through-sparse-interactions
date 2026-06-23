from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))
from data.articulated import ArticulatedConfig, loader
from method.fpt_reproduction.model import OfficialTinyFPT


def mean_from_dist(dist):
    probs = dist.mixture_distribution.probs
    loc = dist.component_distribution.loc
    return (probs[..., None] * loc).sum(dim=-2).float()


def std_from_dist(dist):
    probs = dist.mixture_distribution.probs
    loc = dist.component_distribution.loc
    cov = dist.component_distribution.covariance_matrix
    mean = (probs[..., None] * loc).sum(dim=-2)
    second = (probs[..., None, None] * (cov + loc[..., :, None] * loc[..., None, :])).sum(dim=-3)
    var = torch.diagonal(second - mean[..., :, None] * mean[..., None, :], dim1=-2, dim2=-1).clamp_min(1e-8).sum(dim=-1)
    return torch.sqrt(var).float()


def monte_carlo_kl_score(conditional, unconditional, samples: int = 8) -> torch.Tensor:
    """Estimate KL[p(f(q)|poke,image) || p(f(q)|image)] per query point.

    The paper uses a matched-bound GMM approximation for moving-part
    segmentation. This Monte Carlo estimate preserves the same computation:
    segmentation is driven by how much the poke changes the predicted motion
    distribution, not by thresholding a single flow prediction.
    """
    draws = conditional.sample((samples,))
    cond_lp = conditional.log_prob(draws)
    uncond_lp = unconditional.log_prob(draws)
    return (cond_lp - uncond_lp).mean(dim=0).clamp_min(0.0).float()


def build_nested_training_tensors(batch: dict[str, torch.Tensor], context_pokes: int, targets_per_context: int):
    """Construct the paper-style nested poke/query layout from dense grid labels.

    The procedural benchmark exposes one canonical user poke plus a dense query
    grid. For training, additional teacher-forced poke tokens are sampled from
    that grid while query groups are independently sampled for each context.
    """
    query_pos = batch["query_pos"]
    query_flow = batch["query_flow"]
    b, n_grid, _ = query_pos.shape
    device = query_pos.device
    context_pokes = max(1, int(context_pokes))
    targets_per_context = max(1, min(int(targets_per_context), n_grid))

    poke_pos = query_pos.new_empty((b, context_pokes, 2))
    poke_flow = query_flow.new_empty((b, context_pokes, 2))
    poke_pos[:, 0] = batch["poke_pos"][:, 0]
    poke_flow[:, 0] = batch["poke_flow"][:, 0]
    if context_pokes > 1:
        idx = torch.randint(n_grid, (b, context_pokes - 1), device=device)
        gather_idx = idx[..., None].expand(-1, -1, 2)
        poke_pos[:, 1:] = torch.gather(query_pos, 1, gather_idx)
        poke_flow[:, 1:] = torch.gather(query_flow, 1, gather_idx)

    q_idx = torch.randint(n_grid, (b, context_pokes, targets_per_context), device=device)
    flat_idx = q_idx.flatten(1)
    flat_gather = flat_idx[..., None].expand(-1, -1, 2)
    nested_query_pos = torch.gather(query_pos, 1, flat_gather).reshape(b, context_pokes, targets_per_context, 2)
    nested_query_flow = torch.gather(query_flow, 1, flat_gather).reshape(b, context_pokes, targets_per_context, 2)
    return poke_pos, poke_flow, nested_query_pos, nested_query_flow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="outputs/fpt_synthetic")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--train-n", type=int, default=20000)
    ap.add_argument("--eval-n", type=int, default=512)
    ap.add_argument("--train-seed", type=int, default=100)
    ap.add_argument("--eval-seed", type=int, default=9000)
    ap.add_argument("--flow-scale", type=float, default=0.20)
    ap.add_argument("--zero-poke-prob", type=float, default=0.0)
    ap.add_argument("--kl-samples", type=int, default=8)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--d-head", type=int, default=16)
    ap.add_argument("--image-embed-dim", type=int, default=64)
    ap.add_argument("--context-pokes", type=int, default=4)
    ap.add_argument("--targets-per-context", type=int, default=48)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    cfg = ArticulatedConfig(flow_scale=args.flow_scale)
    model = OfficialTinyFPT(
        width=args.width,
        depth=args.depth,
        d_head=args.d_head,
        image_embed_dim=args.image_embed_dim,
        image_size=cfg.image_size,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    train_iter = iter(loader(args.train_n, args.batch_size, seed=args.train_seed, shuffle=True, cfg=cfg))
    last = {}
    model.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(loader(args.train_n, args.batch_size, seed=args.train_seed + step, shuffle=True, cfg=cfg))
            batch = next(train_iter)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        poke_pos, poke_flow, query_pos, query_flow = build_nested_training_tensors(
            batch,
            context_pokes=args.context_pokes,
            targets_per_context=args.targets_per_context,
        )
        if torch.rand((), device=device) < args.zero_poke_prob:
            dist = model(batch["image"], poke_pos[:, :0], poke_flow[:, :0], batch["query_pos"])
            query_flow = batch["query_flow"]
        else:
            dist = model.forward_nested_training(batch["image"], poke_pos, poke_flow, query_pos)
            query_flow = query_flow.flatten(1, 2)
        nll = -dist.log_prob(query_flow.double()).float()
        loss = nll.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            pred = mean_from_dist(dist)
            epe = (pred - query_flow).norm(dim=-1).mean()
            last = {"step": step, "loss": float(loss.detach().cpu()), "train_epe": float(epe.detach().cpu())}
            print(json.dumps(last), flush=True)

    torch.save({"model": model.state_dict(), "config": vars(args), "last": last}, out / "checkpoint.pt")
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader(args.eval_n, args.batch_size, seed=args.eval_seed, shuffle=False, num_workers=2, cfg=cfg):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            dist = model(batch["image"], batch["poke_pos"], batch["poke_flow"], batch["query_pos"])
            uncond = model(batch["image"], batch["poke_pos"][:, :0], batch["poke_flow"][:, :0], batch["query_pos"])
            mean = mean_from_dist(dist)
            std = std_from_dist(dist)
            seg_score = monte_carlo_kl_score(dist, uncond, samples=args.kl_samples)
            preds.append({
                "pred_flow": mean.cpu(),
                "pred_std": std.cpu(),
                "seg_score": seg_score.cpu(),
            })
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
        json.dump(
            {
                "method": "official_tiny_flow_poke_transformer",
                "uses_gmm": True,
                "components": model.components,
                "uses_upstream_fpt": True,
                "width": model.width,
                "depth": model.depth,
                "d_head": model.d_head,
                "image_embedder": "local_patch_encoder",
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
