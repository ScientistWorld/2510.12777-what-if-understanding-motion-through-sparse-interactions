"""Benchmark entry point for a trained scaled FPT checkpoint.

python method/fpt_reproduction/predict.py --checkpoint <ckpt.pt> --inputs <inputs.pt> --output <outputs.pt>

Reads the benchmark inputs (image, poke_pos, poke_flow, query_pos) and writes
the per-query GMM (mix_logits, means, scale_tril), the point estimate (the
mixture mean, as in the paper's parallel dense prediction) and the
moving-part probability from the thresholded conditional-vs-unconditional KL.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from method.fpt_reproduction.infer import build_model, predict_arrays  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--drop-pokes", action="store_true", help="ablation: ignore the pokes at inference")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    inputs = torch.load(args.inputs, map_location="cpu", weights_only=True)
    out = predict_arrays(model, inputs, device, {int(k): float(v) for k, v in ckpt["taus"].items()},
                         batch=args.batch_size, drop_pokes=args.drop_pokes)
    out.pop("kl")
    torch.save(out, args.output)


if __name__ == "__main__":
    main()
