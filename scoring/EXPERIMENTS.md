# Experiment Overview

## synthetic_articulated_core

Tests whether a sparse-interaction motion predictor can infer coherent pointwise motion on articulated scenes from one local motion cue. The experiment measures overall flow accuracy, accuracy on moving and static regions, moving-region localization from the method's reported segmentation score, and whether predicted uncertainty is informative about errors.

## synthetic_articulated_large_motion

Tests the same evaluation criteria under stronger interactions, where predicted motion magnitudes are larger and a method that only learns the default scale should degrade. This experiment exists to check robustness beyond the minimum core setting.
