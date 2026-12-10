# Evaluation Targets

Both experiments are scored by `scripts/evaluate_test.sh` (hidden test, 1024
scenes each; ranking) and `scripts/evaluate_train.sh` / `scripts/evaluate.sh`
(visible split, 512 scenes each; development). Metric definitions:
`briefing/evaluation.md`; weights and coefficients: `scoring/reference.json`.

## articulated_single_poke (weight 0.6)

One poke on the moved part of a procedural articulated scene.

- **Primary metric:** `epe` (class-balanced endpoint error, lower is better)
- **Benefit metrics:** `nll` (lower), `pck_moving` (higher), `miou` (higher), `uncertainty_corr` (higher)
- **Constraint metric:** `epe_static` (lower) — static parts of the scene must stay still
- **Reference (hidden test):** epe 0.0073, nll −8.05, pck_moving 0.750, miou 0.725, uncertainty_corr 0.778, epe_static 0.0006
- **Baselines (hidden test):** `poke_radius` epe 0.0167 / pck 0.494 / miou 0.344; `zero_flow` epe 0.0378

## articulated_multi_poke (weight 0.4)

Five pokes: one on the moved part, four on random foreground pixels (moving or static).

- **Primary metric:** `epe` (lower is better)
- **Benefit metrics:** `nll`, `pck_moving`, `miou`, `uncertainty_corr`
- **Constraint metric:** `epe_static`
- **Reference (hidden test):** epe 0.0067, nll −8.09, pck_moving 0.772, miou 0.727, uncertainty_corr 0.790, epe_static 0.0006
- **Baselines (hidden test):** `poke_radius` epe 0.0139 / pck 0.551 / miou 0.338; `zero_flow` epe 0.0376

## How to run

- Reproduce the reference end to end: `bash scripts/reproduce.sh` (or `bash scripts/run.sh` as a job).
- Score every submission on disk: `bash scripts/evaluate_test.sh` (no arguments) → `scoring/scores_test.json`;
  `bash scripts/evaluate_train.sh` → `scoring/scores_train.json`.
