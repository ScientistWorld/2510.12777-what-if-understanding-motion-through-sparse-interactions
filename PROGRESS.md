# Progress

## What Works

- Read the paper and identified the core algorithm: sparse poke/query tokens, image features, query-causal attention, image cross-attention, and full-covariance Gaussian-mixture flow prediction.
- Cloned the official Flow Poke Transformer code release into `method/flow-poke-transformer`.
- Downloaded the released open-set checkpoint into `data/downloads/flow_poke_open_set_base.pt`; `scripts/download.sh` includes the verified HuggingFace URL for fresh clones.
- Implemented a compact Flow Poke Transformer reproduction in `method/fpt_reproduction/`.
- Implemented a method-agnostic procedural articulated-motion dataset in `data/`, a nearest-poke baseline in `baseline/`, and artifact-based evaluation in `eval/`.
- First GPU smoke job completed successfully: the compact FPT trained for 600 steps, produced prediction artifacts, wrote `scoring/scores.json`, and passed `validate.py --compare`.

## Results

- Job `3ee95337-26f` reached `method_runs`.
- Nearest-poke baseline on the initial synthetic benchmark: EPE 0.1570, moving EPE 0.0279, static EPE 0.1624, mIoU 0.0214.
- Compact FPT on the initial synthetic benchmark: EPE 0.1192, moving EPE 0.1627, static EPE 0.1174, mIoU 0.0000, uncertainty correlation -0.1978.
- Interpretation: the method improved mean EPE but did so largely by reducing static-background error. This is not enough for `core_claim`.

## Remaining

- Run the rebalanced synthetic benchmark with larger moving regions and weighted query NLL.
- If the first job supports the core claim, expand to additional settings or use the released checkpoint on real examples where feasible.

## Issues

- The paper's full DAM/TalkingHead evaluation data are not packaged with the paper release.
- The official model release depends on external DINO loading for direct use; compute jobs cannot access internet, so the first reproducible run uses a compact local implementation of the same computational method.
- The initial synthetic generator produced too few moving grid points, making average EPE mostly a static-background metric. The generator and loss have been rebalanced for the next job.

## Deviations from Paper

- **Evaluation data:** the paper evaluates on TalkingHead-1KH/WebVid and Drag-A-Move. This reproduction first uses a tracked procedural articulated-motion benchmark because the full evaluation datasets are not bundled and would require additional acquisition/preprocessing. The substitute preserves the sparse-interaction motion-prediction task and includes non-trivial static, moving, and ambiguous articulated cases. After the first job, the moving regions were enlarged to avoid a trivial mostly-static benchmark.
- **Scale:** the reproduction model is smaller than the paper's open-set model to fit a quick first GPU job. The core computation is preserved: sparse poke/query tokens, image conditioning, query-causal attention, and full-covariance GMM flow prediction.
