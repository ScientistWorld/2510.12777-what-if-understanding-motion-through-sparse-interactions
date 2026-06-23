# Research Direction

## Research Problem

This benchmark asks how to infer scene motion from sparse user interactions. The central question is whether a method can use a small number of point-level motion constraints to predict coherent motion at arbitrary query points, including static regions and uncertain articulated futures.

## Core Contribution

The paper's contribution is sparse-interaction probabilistic motion prediction. Future improvements should stay within that problem: conditioning on images and sparse point motions to predict query-point flow and uncertainty.

## Approach Scope

Scientists may improve the representation, conditioning strategy, uncertainty estimates, data efficiency, training schedule, or model family around the sparse-interaction formulation. Improvements should still solve the same sparse-poke-to-query-flow task and preserve uncertainty outputs that can be evaluated against prediction error.

## Out of Bounds

- Replacing sparse interaction with dense optical-flow supervision at inference time.
- Using a video sequence or future frame as an input to the predictor.
- Solving only segmentation or only image editing while bypassing query-point flow prediction.
- Training on external motion datasets for the synthetic benchmark unless every compared method receives the same data under a revised benchmark.
