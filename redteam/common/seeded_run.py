"""Run the reference method (method/fpt_reproduction/run.py) unchanged, but with
a different torch seed.

run.py hard-codes ``torch.manual_seed(7)``. We replace only the *first* call
with ``torch.manual_seed($RT_SEED)`` so the model init, shuffling and nested
poke sampling all change, while the method code itself is untouched. Later
calls (e.g. DataLoader workers) are passed through.
"""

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
sys.argv = ["run.py"] + sys.argv[1:]
runpy.run_path("/home/user/method/fpt_reproduction/run.py", run_name="__main__")
