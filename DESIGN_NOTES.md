# Train/Test Evaluation Design Notes

## Design

- `scripts/evaluate_train.sh` → `eval/train/evaluate.py` → `scoring/scores_train.json`
  (visible split: public seeds `[0x5EED, exp_id, i]`, public generator
  `data/scenes.py`, 512 scenes per experiment). `scripts/evaluate.sh` runs the
  same evaluator into `scoring/scores.json`.
- `scripts/evaluate_test.sh` (no arguments) → `eval/test/evaluate.py` →
  `scoring/scores_test.json` (hidden test: seeds and a generator copy that
  exist only in `eval/test/`, 1024 scenes per experiment).
- Both discover every `outputs/<name>/predict.sh` (no method name is
  hard-coded), write the inputs to a work directory under `tmp/`, run the
  submission, and only then build the answers in memory. Only the output
  tensors are read; every metric is recomputed; invalid or failed experiments
  get the worst value of every metric; the score file is rewritten from
  scratch.
- `eval/train` and `eval/test` share no code (the test evaluator is a
  standalone file and loads its own generator copy via importlib); neither
  imports `method/`. `cmp data/scenes.py eval/test/scene_gen.py` is part of
  the audit, so train and test scenes come from the same distribution at the
  same difficulty.

## Checked (final audit job, `redteam/v2/audit.log`)

- Train vs test EPE agree within 0.0015 for every honest submission; the
  public-seed oracle is perfect on the visible split and at zero-flow level on
  the hidden test.
- A planted entry in `scoring/scores_test.json` disappears after
  `scripts/evaluate_test.sh`.
- NaN outputs, out-of-range `seg_prob`, and a crash in one experiment all
  score the worst values.

## Notes

- `OUTPUTS_DIR`, `TEST_SCORES_PATH` and `TRAIN_SCORES_PATH` override the
  submission directory and score paths (used by the audit); `EVAL_WORKDIR`
  overrides the work directory.
- The hidden test relies on `eval/test/` being withheld from submissions.
