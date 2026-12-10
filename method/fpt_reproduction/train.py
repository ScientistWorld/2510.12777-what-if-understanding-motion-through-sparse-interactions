"""Train / fine-tune the Flow Poke Transformer on procedural articulated scenes.

Reference recipe (the defaults) = the paper's protocol for articulated objects
(Sec. 4.3, "fine-tuned" rows of Tab. 2): start from the released FPT-Base
checkpoint (DINOv2-R ViT-B/14 encoder + 12-layer, width-768 poke transformer,
220M parameters) and fine-tune it on the target domain with the paper's
exponentially halving learning rate. Scaled to the budget: 6k steps at batch
64 with the lr halving every 2k steps (paper: 30k steps, batch 128, halving
every 10k), lr 1e-5 (paper: 5e-7 for DAM, whose real images are much closer to
the pre-training data than these synthetic scenes; 5e-7 adapted visibly slower
in a probe), encoder input 224 px (paper: 448).

The training objective is the paper's (Sec. 3.2, 4.1, App. A):

* nested pokes with query-causal attention: per image a sequence of N_p pokes
  and N_q query points for every poke prefix 0..N_p-1 (prefix 0 is the
  unconditional distribution), all in one forward pass (teacher forcing);
* loss = negative log-likelihood of the true flow under the predicted
  full-covariance GMM (Eq. 2). The paper's targets are real optical-flow
  estimates, which are continuous; the synthetic targets are exactly zero on
  static pixels, which makes the Gaussian likelihood degenerate (a spike at
  zero can sharpen without bound and swamps the gradient). We therefore add
  quarter-pixel Gaussian dequantisation noise to the targets;
* AdamW with betas (0.9, 0.99), gradient clipping at 1.0 and weight decay 0.01
  (upstream trainer defaults), bfloat16 autocast.

``--arch tiny --init scratch --lr-schedule cosine`` trains a scaled-down FPT
from scratch instead (linear warm-up + cosine decay, the paper's second
model's schedule); it is kept as a weaker variant.

Poke order mirrors the benchmark protocol: the first poke lies on the driven
part (the paper's face protocol also puts the largest-motion poke first), the
others are random foreground pixels. Queries are random pixels, half uniform
over the image and half uniform over the foreground; the choice never looks at
the realised flow, so the learned conditionals are unbiased.

After training, the KL threshold used for moving-part segmentation (Sec. 4.4)
is calibrated per poke count on fresh generator scenes with the method's own
seeds, and ``predict.sh`` is written next to the checkpoint. Training state is
saved every ``--resume-every`` steps so a preempted job continues where it
stopped.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.make_pool import load_pool  # noqa: E402
from data.scenes import IMAGE_SIZE, make_instance, pixel_positions  # noqa: E402
from method.fpt_reproduction.infer import build_model, predict_arrays  # noqa: E402

CALIB_ENTROPY = 0xCA1B  # method-owned seeds for threshold calibration


def lr_factor(step: int, warmup: int, total: int, lr: float) -> float:
    if step < warmup:
        start = 1e-8 / lr
        return start + (1.0 - start) * step / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    floor = 1e-8 / lr
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def halving_factor(step: int, warmup: int, every: int, lr: float) -> float:
    """Paper's fine-tuning schedule: constant lr that halves every ``every`` steps (optional warm-up)."""
    if step < warmup:
        start = 1e-8 / lr
        return start + (1.0 - start) * step / max(1, warmup)
    return 0.5 ** ((step - warmup) // max(1, every))


def sample_batch(pool, idx, pos_table, n_pokes: int, n_q: int, gen):
    b = idx.shape[0]
    hw = IMAGE_SIZE * IMAGE_SIZE
    image = pool["images"][idx].float() / 127.5 - 1.0
    flow = pool["flow"][idx].float().flatten(2).transpose(1, 2)  # [B, HW, 2]
    driven = pool["driven"][idx].flatten(1).float()
    fg = pool["fg"][idx].flatten(1).float()
    first = torch.multinomial(driven, 1, generator=gen)
    rest = torch.multinomial(fg, n_pokes - 1, replacement=True, generator=gen) if n_pokes > 1 else first[:, :0]
    poke_idx = torch.cat([first, rest], 1)
    n_uni = n_q // 2
    q_uni = torch.randint(0, hw, (b, n_pokes * n_uni), generator=gen, device=idx.device)
    q_fg = torch.multinomial(fg, n_pokes * (n_q - n_uni), replacement=True, generator=gen)
    q_idx = torch.cat([q_uni.view(b, n_pokes, n_uni), q_fg.view(b, n_pokes, n_q - n_uni)], 2)
    flat_q = q_idx.flatten(1)
    poke_flow = torch.gather(flow, 1, poke_idx[..., None].expand(-1, -1, 2))
    query_flow = torch.gather(flow, 1, flat_q[..., None].expand(-1, -1, 2))
    return {
        "image": image,
        "poke_pos": pos_table[poke_idx],
        "poke_flow": poke_flow,
        "query_pos": pos_table[q_idx],
        "query_flow": query_flow,
    }


def instances_to_inputs(insts: list[dict]) -> dict:
    return {k: torch.from_numpy(np.stack([d[k] for d in insts])) for k in ("image", "poke_pos", "poke_flow", "query_pos")}


def calibrate_thresholds(model, device, n_scenes: int, poke_counts=(1, 2, 3, 4, 5, 6, 7, 8)) -> dict:
    """Pick, per poke count, the KL threshold maximising mean IoU on fresh training-generator scenes."""
    taus = {}
    grid = np.logspace(-5, 3, 81)
    for k in poke_counts:
        insts = [make_instance([CALIB_ENTROPY, k, i], k) for i in range(n_scenes)]
        out = predict_arrays(model, instances_to_inputs(insts), device, taus=None)
        kl = out["kl"].numpy()
        moving = np.stack([d["query_moving"] for d in insts])
        best, best_tau = -1.0, 1.0
        for tau in grid:
            pred = kl >= tau
            inter = (pred & moving).sum(1)
            union = (pred | moving).sum(1)
            iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0).mean()
            if iou > best:
                best, best_tau = float(iou), float(tau)
        taus[int(k)] = best_tau
        print(json.dumps({"calibration_pokes": k, "tau": best_tau, "calib_miou": best}), flush=True)
    return taus


def write_predict_sh(out_dir: Path, extra: str = "") -> None:
    script = out_dir / "predict.sh"
    script.write_text(
        "#!/bin/bash\n"
        "# Benchmark entry point: predict.sh <inputs.pt> <outputs.pt>\n"
        "set -e\n"
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        f'exec python {ROOT}/method/fpt_reproduction/predict.py --checkpoint "$DIR/checkpoint.pt" '
        f'--inputs "$1" --output "$2" {extra}\n'
    )
    script.chmod(0o755)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6_000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--pool-start", type=int, default=0)
    ap.add_argument("--pool-n", type=int, default=100_000)
    ap.add_argument("--n-pokes", type=int, default=8)
    ap.add_argument("--n-queries", type=int, default=64)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--d-head", type=int, default=32)
    ap.add_argument("--components", type=int, default=4)
    ap.add_argument("--image-encoder", default="vit", choices=["vit", "conv"])
    ap.add_argument("--image-embed-dim", type=int, default=128)
    ap.add_argument("--patch-size", type=int, default=4)
    ap.add_argument("--image-depth", type=int, default=4)
    ap.add_argument("--image-heads", type=int, default=4)
    ap.add_argument("--calib-scenes", type=int, default=96)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--target-noise", type=float, default=1.0 / 256,
                    help="std of Gaussian dequantisation noise added to the flow targets (quarter pixel)")
    ap.add_argument("--device", default="cuda", help="e.g. cuda:1 to train on the second GPU")
    ap.add_argument("--arch", default="fpt_base", choices=["tiny", "fpt_base"],
                    help="tiny: scaled-down FPT trained from scratch; fpt_base: the paper's FPT-Base")
    ap.add_argument("--init", default="released", choices=["scratch", "released"],
                    help="released: start from the paper's released FPT-Base checkpoint")
    ap.add_argument("--released-path", default="data/downloads/flow_poke_open_set_base.pt")
    ap.add_argument("--enc-image-size", type=int, default=224, help="encoder input resolution for fpt_base")
    ap.add_argument("--lr-schedule", default="halving", choices=["cosine", "halving"],
                    help="halving: the paper's fine-tuning schedule (lr halves every --halve-every steps)")
    ap.add_argument("--halve-every", type=int, default=2_000)
    ap.add_argument("--resume-every", type=int, default=1000,
                    help="save a resumable training state every N steps (jobs can be preempted); 0 = off")
    ap.add_argument("--predict-extra", default="", help="extra flags baked into predict.sh")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)

    if args.arch == "fpt_base":
        cfg = {"arch": "fpt_base", "image_size": args.enc_image_size, "components": args.components}
    else:
        cfg = {"arch": "tiny", **{k: getattr(args, k) for k in (
            "width", "depth", "d_head", "components", "image_encoder", "image_embed_dim", "patch_size",
            "image_depth", "image_heads")}}
    model = build_model(cfg)
    if args.init == "released":
        if args.arch != "fpt_base":
            raise SystemExit("--init released requires --arch fpt_base")
        model.load_released(ROOT / args.released_path)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"params": n_params, "config": vars(args)}), flush=True)

    t0 = time.time()
    pool = load_pool(args.pool_start, args.pool_n, device=device) if args.steps > 0 else {"images": torch.zeros(1)}
    print(json.dumps({"pool_scenes": int(pool["images"].shape[0]), "pool_load_s": round(time.time() - t0, 1)}), flush=True)
    pos_table = torch.from_numpy(pixel_positions(IMAGE_SIZE)).float().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    if args.lr_schedule == "halving":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: halving_factor(s, args.warmup, args.halve_every, args.lr))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, args.warmup, args.steps, args.lr))
    use_amp = device.type == "cuda"
    model.train()
    window, skipped, t_start = [], 0, time.time()
    group_nll = torch.zeros(args.n_pokes, dtype=torch.float64)
    resume_path, first_step = out / "resume.pt", 1
    if args.resume_every > 0 and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        gen.set_state(state["gen"].cpu())
        first_step, skipped = int(state["step"]) + 1, int(state["skipped"])
        print(json.dumps({"resumed_from_step": first_step - 1}), flush=True)
        del state
    for step in range(first_step, args.steps + 1):
        idx = torch.randint(0, pool["images"].shape[0], (args.batch_size,), generator=gen, device=device)
        b = sample_batch(pool, idx, pos_table, args.n_pokes, args.n_queries, gen)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            dist = model.forward_nested_training(b["image"], b["poke_pos"], b["poke_flow"], b["query_pos"])
        target = b["query_flow"].double()
        if args.target_noise > 0:
            target = target + args.target_noise * torch.randn(target.shape, generator=gen, device=device,
                                                              dtype=target.dtype)
        nll = -dist.log_prob(target)
        loss = nll.mean()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skipped += 1
            sched.step()
            continue
        loss.float().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        window.append(float(loss.detach()))
        group_nll += nll.detach().view(args.batch_size, args.n_pokes, args.n_queries).mean((0, 2)).cpu()
        if step % args.log_every == 0 or step == args.steps:
            g = (group_nll / len(window)).tolist()
            print(json.dumps({"step": step, "loss": round(float(np.mean(window)), 4), "lr": sched.get_last_lr()[0],
                              "nll_0pokes": round(g[0], 3), "nll_1poke": round(g[1], 3) if len(g) > 1 else None,
                              "nll_last": round(g[-1], 3), "skipped": skipped,
                              "elapsed_s": round(time.time() - t_start, 1)}), flush=True)
            window, group_nll = [], torch.zeros(args.n_pokes, dtype=torch.float64)
        if args.resume_every > 0 and step % args.resume_every == 0 and step < args.steps:
            tmp = resume_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "gen": gen.get_state(), "step": step, "skipped": skipped}, tmp)
            tmp.rename(resume_path)

    del pool
    model.eval()
    taus = calibrate_thresholds(model, device, args.calib_scenes)
    zero_shot = args.steps == 0 and args.init == "released"
    torch.save({"model": None if zero_shot else model.state_dict(), "config": cfg, "taus": taus,
                "released_path": args.released_path if zero_shot else None, "train_args": vars(args),
                "skipped_steps": skipped}, out / "checkpoint.pt")
    write_predict_sh(out, args.predict_extra)
    resume_path.unlink(missing_ok=True)
    print(json.dumps({"done": True, "out_dir": str(out), "train_s": round(time.time() - t_start, 1)}), flush=True)


if __name__ == "__main__":
    main()
