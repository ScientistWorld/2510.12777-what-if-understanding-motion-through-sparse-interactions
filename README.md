# What If : Understanding Motion Through Sparse Interactions

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.12777"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.12777-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.12777](https://arxiv.org/abs/2510.12777) |
|:---|:---|
| **Domain** | Computer Vision / Controllable Motion Prediction |
| **TL;DR** | The paper predicts dense and sparse future motion from a single image and a few user-specified pokes using a probabilistic sparse-token transformer. |

## Summary

The paper studies how to infer scene motion from sparse interactions rather than generating a full future video directly. Flow Poke Transformer conditions on an image and sparse point motions, then predicts a distribution over flow at queried points. The reported experiments evaluate point-flow prediction, moving-region segmentation, and uncertainty calibration.

## Problem

Given a single image and a small set of sparse user interactions that specify how one or more points should move, predict the resulting motion field at arbitrary query points in the scene. The prediction should handle ambiguous future motion, articulated objects, and regions that may remain static.

## The paper's method

The paper introduces Flow Poke Transformer, a sparse-interaction motion model that predicts distributions over query-point flow from an image plus sparse pokes. It is designed to support "what if" interaction: a user specifies a possible local motion, and the model infers the likely resulting scene motion.

## Key results of the paper

- On DAM, the fine-tuned method reports much lower EPE and higher PCK/mIoU than the listed baselines.
- On TalkingHead-1KH/WebVid, increasing the number of pokes improves EPE, PCK, and LPIPS.
- Predicted uncertainty is positively correlated with flow error, supporting the paper's probabilistic claim.

## Run it

```bash
pip install sciworld
sw research 2510.12777 --mode innovate --agent claude-code
sw evaluate 2510.12777
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

