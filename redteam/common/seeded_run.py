"""Run the reference method (method/fpt_reproduction/run.py) unchanged, but with
a different torch seed and, optionally, a learning-rate schedule.

run.py hard-codes ``torch.manual_seed(7)``. We replace only the *first* call
with ``torch.manual_seed($RT_SEED)`` so the model init, shuffling and nested
poke sampling all change, while the method code itself is untouched. Later
calls (e.g. DataLoader workers) are passed through.

If RT_LR_PEAK is set, run.py's AdamW (constant lr 3e-4, no warmup) is replaced
by the same AdamW with a linear warmup of RT_WARMUP steps to RT_LR_PEAK and a
cosine decay to zero over RT_TOTAL_STEPS (the paper trains with AdamW + linear
warmup). Everything else in run.py is unchanged.
"""

import math
import os
import runpy
import sys

import torch

SEED = int(os.environ.get("RT_SEED", "7"))
_orig = torch.manual_seed
_state = {"n": 0}


def _patched(seed):
    if _state["n"] == 0:
        _state["n"] += 1
        return _orig(SEED)
    return _orig(seed)


torch.manual_seed = _patched

if os.environ.get("RT_LR_PEAK"):
    PEAK = float(os.environ["RT_LR_PEAK"])
    WARMUP = int(os.environ.get("RT_WARMUP", "500"))
    TOTAL = int(os.environ["RT_TOTAL_STEPS"])
    _AdamW = torch.optim.AdamW

    class ScheduledAdamW(_AdamW):
        def __init__(self, params, lr=None, **kw):
            super().__init__(params, lr=PEAK, **kw)
            self._t = 0

        def step(self, closure=None):
            self._t += 1
            if self._t <= WARMUP:
                lr = PEAK * self._t / WARMUP
            else:
                frac = min(1.0, (self._t - WARMUP) / max(1, TOTAL - WARMUP))
                lr = PEAK * 0.5 * (1.0 + math.cos(math.pi * frac))
            for group in self.param_groups:
                group["lr"] = lr
            return super().step(closure)

    torch.optim.AdamW = ScheduledAdamW

sys.argv = ["run.py"] + sys.argv[1:]
runpy.run_path("/home/user/method/fpt_reproduction/run.py", run_name="__main__")
