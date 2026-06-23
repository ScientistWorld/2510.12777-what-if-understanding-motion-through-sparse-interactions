# Scientist Constraints

## Model

For `synthetic_articulated_core`, submissions must use a sparse-interaction motion-prediction model that accepts the same inputs: image, sparse poke positions, sparse poke flow, and query positions. The submitted model must not use a larger image resolution, larger query grid, or additional supervision unless the evaluation configuration is updated for every method.

## Data

Use only the procedural articulated-motion generator in `data/articulated.py` with the evaluator's fixed test seed. External motion datasets, extra labels, or manually curated test examples are not allowed for this benchmark.

## Output Contract

Methods must write `predictions.pt` with `pred_flow`, `pred_std`, `seg_score`, and benchmark metadata: `eval_seed`, `eval_n`, `flow_scale`, `grid_size`, and `image_size`. Evaluation reconstructs `target_flow` and `moving_mask` from `data/articulated.py`; methods must not provide labels in the artifact.

## Compliance Checklist

- [ ] Uses the fixed `data/articulated.py` benchmark and test seed.
- [ ] Produces the standard prediction artifact without labels.
- [ ] Does not train or tune on the evaluator's held-out seed.
- [ ] Does not increase input resolution, query count, or dataset size for only one method.
