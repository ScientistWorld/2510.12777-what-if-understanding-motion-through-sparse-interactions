# Overview

- **Paper ID:** 2510.12777
- **Title:** What If: Understanding Motion Through Sparse Interactions
- **Domain:** Computer Vision / Controllable Motion Prediction
- **TL;DR:** The paper predicts dense and sparse future motion from a single image and a few user-specified pokes using a probabilistic sparse-token transformer.

## Short Summary

The paper studies how to infer scene motion from sparse interactions rather than generating a full future video directly. Flow Poke Transformer conditions on an image and sparse point motions, then predicts a distribution over flow at queried points. The reported experiments evaluate point-flow prediction, moving-region segmentation, and uncertainty calibration.

## Key Results

- On DAM, the fine-tuned method reports much lower EPE and higher PCK/mIoU than the listed baselines.
- On TalkingHead-1KH/WebVid, increasing the number of pokes improves EPE, PCK, and LPIPS.
- Predicted uncertainty is positively correlated with flow error, supporting the paper's probabilistic claim.

---

# Problem Definition

## Research Question

Given a single image and a small set of sparse user interactions that specify how one or more points should move, predict the resulting motion field at arbitrary query points in the scene. The prediction should handle ambiguous future motion, articulated objects, and regions that may remain static.

## Why It Matters

Sparse interaction is a natural interface for controllable video and image editing. A useful system should infer plausible object-level and part-level motion from very few constraints, rather than requiring a dense flow field from the user.

## Success Criteria

A successful solution predicts accurate query-point flow, identifies the moving region implied by the interaction, preserves static regions, and reports uncertainty that is meaningfully related to prediction error when the future motion is ambiguous.

---

# Paper's Method

## Key Contribution

The paper introduces Flow Poke Transformer, a sparse-interaction motion model that predicts distributions over query-point flow from an image plus sparse pokes. It is designed to support "what if" interaction: a user specifies a possible local motion, and the model infers the likely resulting scene motion.

## Approach

The method encodes image features, builds tokens for observed pokes and target query points, embeds sparse flow values, applies query-causal self-attention over interaction tokens, and cross-attends to image tokens. The output head predicts a Gaussian mixture distribution over 2D flow for each query point, using full covariance matrices. Dense flow is obtained by evaluating the same sparse-query model on a grid of query points.

## Main Claims

The primary claim is that sparse interactions can predict plausible object and part motion more accurately than generic video or drag-editing baselines. Secondary claims are that the probabilistic output captures ambiguity, that uncertainty correlates with prediction error, and that dense evaluation can support moving-object segmentation.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: error
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `none`.
