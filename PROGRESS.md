# Progress

## What Works

- Read the paper and identified the core algorithm: sparse poke/query tokens, image features, query-causal attention, image cross-attention, and full-covariance Gaussian-mixture flow prediction.
- Cloned the official Flow Poke Transformer code release into `method/flow-poke-transformer`.
- Downloaded the released open-set checkpoint into `data/downloads/flow_poke_open_set_base.pt`; `scripts/download.sh` includes the verified HuggingFace URL for fresh clones.
- Implemented a compact Flow Poke Transformer reproduction in `method/fpt_reproduction/`.
- Implemented a method-agnostic procedural articulated-motion dataset in `data/`, a nearest-poke baseline in `baseline/`, and artifact-based evaluation in `eval/`.

## Results

No compute job has completed yet in this turn. `scripts/run.sh` is configured to run a baseline, train the compact FPT reproduction on the synthetic benchmark, evaluate both artifacts, and validate scores.

## Remaining

- Submit and inspect the first GPU job.
- If training runs but the method does not beat the nearest-poke baseline, tune training length, model size, or dataset difficulty without changing the algorithm.
- If the first job supports the core claim, expand to additional settings or use the released checkpoint on real examples where feasible.

## Issues

- The paper's full DAM/TalkingHead evaluation data are not packaged with the paper release.
- The official model release depends on external DINO loading for direct use; compute jobs cannot access internet, so the first reproducible run uses a compact local implementation of the same computational method.

## Deviations from Paper

- **Evaluation data:** the paper evaluates on TalkingHead-1KH/WebVid and Drag-A-Move. This reproduction first uses a tracked procedural articulated-motion benchmark because the full evaluation datasets are not bundled and would require additional acquisition/preprocessing. The substitute preserves the sparse-interaction motion-prediction task and includes non-trivial static, moving, and ambiguous articulated cases.
- **Scale:** the reproduction model is smaller than the paper's open-set model to fit a quick first GPU job. The core computation is preserved: sparse poke/query tokens, image conditioning, query-causal attention, and full-covariance GMM flow prediction.
