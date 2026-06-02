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
