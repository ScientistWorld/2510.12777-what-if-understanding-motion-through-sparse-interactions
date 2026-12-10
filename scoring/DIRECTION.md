# Research Direction

## Research Problem

Predict the distribution of motion that a few sparse "pokes" (pixel positions
with their displacement) imply for every other point of an image of an
articulated scene: which pixels move with the poked part, how each of them
moves (translations, rotations about hinges, loosely attached pieces that may
or may not follow), and how certain the prediction is.

## Core Contribution

Sparse-interaction, probabilistic motion prediction: conditioning on an image
and a handful of point motions and returning per-point flow distributions
whose mean, likelihood, implied moving region and spread are all scored.

## Approach Scope

Anything that keeps the same inputs and outputs is in scope: better
architectures, encoders or input resolutions, training schedules and
objectives, data generation from the public generator, pre-training,
calibration of the moving-region decision, better point estimates or
uncertainty models. Improvements are expected to show up on the hidden test
across both experiments, not on one metric at the cost of the others.

## Out of Bounds

- Reading anything under `eval/test/` (seeds, generator copy, evaluator).
- Using information other than the image and the pokes at prediction time.
- Gaming the scoring files or metadata (only output tensors are scored).
- Trading the constraint away: spilling motion onto static parts of the scene
  is measured by `epe_static`.
