# Evaluation

## Metrics

- `epe`: mean endpoint error between predicted and target 2D flow; lower is better.
- `pck_0.05`: fraction of query points with endpoint error below 0.05 in normalized image coordinates; higher is better.
- `miou`: intersection-over-union for the predicted moving region; higher is better.
- `moving_epe` and `static_epe`: endpoint error on moving and static query points; lower is better.
- `uncertainty_corr`: Pearson correlation between predicted uncertainty and endpoint error; higher is better.
- `gmm_components` and `uses_gmm`: constraint metrics that check whether the submitted method preserves the probabilistic multi-modal output format used by the benchmark.

## Baselines and Targets

The paper reports results on TalkingHead-1KH/WebVid and Drag-A-Move. Key reference targets include lower EPE and higher PCK/mIoU than video-generation and drag-editing baselines, plus positive uncertainty calibration between predicted flow variance and prediction error.

This reproduction also defines `synthetic_articulated_core`, a compact articulated-motion benchmark used because the paper's full evaluation datasets are not bundled in the release. It uses the same metric families and a fixed procedural split.

## Evaluation Protocol

Methods write prediction artifacts containing `pred_flow`, `pred_std`, `seg_score`, `target_flow`, and `moving_mask`. `scripts/evaluate.sh` reads these artifacts through `eval/` and writes `scoring/scores.json`. The evaluator never imports from `method/`, so future submissions can use a different implementation as long as they produce the same artifact format.
