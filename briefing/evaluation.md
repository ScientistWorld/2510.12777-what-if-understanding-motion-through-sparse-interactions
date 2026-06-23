# Evaluation

## Metrics

- `epe`: mean endpoint error between predicted and target 2D flow; lower is better.
- `pck_0.05`: fraction of query points with endpoint error below 0.05 in normalized image coordinates; higher is better.
- `miou`: intersection-over-union for the predicted moving region; higher is better.
- `moving_epe` and `static_epe`: endpoint error on moving and static query points; lower is better.
- `uncertainty_corr`: Pearson correlation between predicted uncertainty and endpoint error; higher is better.
- `distribution_components` and `uncertainty_output`: constraint checks reported in the scores as `gmm_components` and `uses_gmm`. They verify that a submission exposes an uncertainty distribution in the expected artifact fields, while the scientific score is driven by prediction quality and calibration rather than by a specific implementation.

## Baselines and Targets

The paper reports results on TalkingHead-1KH/WebVid and Drag-A-Move. Key reference targets include lower EPE and higher PCK/mIoU than video-generation and drag-editing baselines, plus positive uncertainty calibration between predicted flow variance and prediction error.

This reproduction also defines `synthetic_articulated_core`, a compact articulated-motion benchmark used because the paper's full evaluation datasets are not bundled in the release. It uses the same metric families and a fixed procedural split.

## Evaluation Protocol

Methods write prediction artifacts containing `pred_flow`, `pred_std`, `seg_score`, and metadata fields such as `eval_seed`, `eval_n`, `flow_scale`, `grid_size`, and `image_size`. The artifacts should not contain labels. `scripts/evaluate.sh` reads these artifacts through `eval/`, reconstructs the held-out targets from the public data generator and artifact metadata, and writes `scoring/scores.json`. The evaluator never imports from `method/`, so future submissions can use a different implementation as long as they produce the same prediction format.
