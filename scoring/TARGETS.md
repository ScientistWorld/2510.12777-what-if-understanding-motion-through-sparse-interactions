# Evaluation Targets

## Primary: synthetic_articulated_core

Tests whether sparse interactions can predict query-point motion on articulated scenes where only some parts move and future motion can be ambiguous.

- **Primary metric:** `epe` (lower is better)
- **Secondary benefit metrics:** `pck_0.05`, `miou`, `moving_epe`
- **Constraint metrics:** `static_epe`, `uncertainty_corr`, `uses_distribution`, `distribution_components`
- **Run:** `bash scripts/reproduce.sh`, or evaluate an existing artifact with `bash scripts/evaluate.sh <run_dir> <method_name>`

## Robustness: synthetic_articulated_large_motion

Tests the same sparse-interaction prediction problem with larger interaction magnitudes, which checks whether the claimed effect survives a shifted motion scale.

- **Primary metric:** `epe` (lower is better)
- **Secondary benefit metrics:** `pck_0.05`, `miou`, `moving_epe`
- **Constraint metrics:** `static_epe`, `uncertainty_corr`, `uses_distribution`, `distribution_components`
- **Run:** `bash scripts/run.sh`
