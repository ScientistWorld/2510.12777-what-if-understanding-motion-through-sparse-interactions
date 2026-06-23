# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. Both scripts discover artifacts or accept an explicit run directory; there is no fixed future-method name.
- Checked that both slices score saved `predictions.pt` artifacts instead of regenerating the method inline, so future method changes can affect scores.
- Checked for train/test cross-imports. The only train references in test are comments and the train manifest/score inputs used to identify which artifacts to rescore.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n scripts/evaluate_train.sh` and `bash -n scripts/evaluate_test.sh`.

## Changed

- Added `seg_auc` to both train and test evaluators. This is a threshold-independent moving-part ranking metric, so a method cannot tune only the visible mIoU threshold sweep as easily.
- Added `motion_mean_abs_error` to both train and test evaluators. This penalizes methods that reduce endpoint error by globally shrinking or inflating motion magnitude rather than predicting the scene motion scale.
- Updated `scoring/reference.json` so every metric definition has `higher_is_better`, `coefficient`, and `description`.
- Added `seg_auc` and `motion_mean_abs_error` metric entries to both synthetic articulated experiments.

## Runtime Concerns For Next Iteration

- I did not run the evaluators or generate scores in this design pass. The runner should verify that the two new metrics appear in both train and test score files.
- `seg_auc` sorts all query scores in a slice. It should be lightweight at current artifact sizes, but the runner should watch runtime if future artifacts greatly increase `eval_n` or grid resolution.
- The split is still deterministic even/odd slicing of the same saved artifact. This is appropriate for a lightweight artifact-rescoring harness, but it mainly catches per-sample overfit and metric-threshold gaming; it is not a stronger OOD split.
- The effectiveness of `motion_mean_abs_error` depends on methods producing prediction artifacts on the same normalized coordinate scale as the current method.
