# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-02 23:40] - none
- Read the paper and identified the sparse-interaction motion prediction task, metrics, and core Flow Poke Transformer algorithm.
- Cloned the official code release and downloaded the released open-set checkpoint.
- Implemented a compact reproduction model, procedural articulated-motion benchmark, nearest-poke baseline, evaluator, and runnable scripts.
- Prepared the first GPU job to test whether the method runs end-to-end and improves over the baseline.

### [2026-06-03 00:05] - method_runs
- Job `3ee95337-26f` completed with exit code 0.
- The compact Flow Poke Transformer trained end-to-end, emitted full-covariance GMM prediction artifacts, and passed the reusable evaluator.
- Mean EPE improved over the nearest-poke baseline, but moving-region and uncertainty metrics were weak, so `core_claim` is not yet reached.

### [2026-06-03 00:12] - core_claim
- Job `7bc6ba51-278` completed with exit code 0 on the rebalanced synthetic articulated benchmark.
- Compact FPT beat the nearest-poke baseline on mean EPE, PCK, moving-region mIoU, static-region error, and uncertainty calibration.
- The method preserved the paper's probabilistic constraint by emitting a 4-component GMM flow distribution.

## Stop Justification
- Not stopped.
