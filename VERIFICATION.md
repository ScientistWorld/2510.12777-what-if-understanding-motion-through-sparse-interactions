# Verification Report

## Initial Assessment

The workspace started this verification pass at `core_claim_plus`. That milestone is justified by the successful upstream-FPT wrapper reproduction on two scaled procedural articulated-motion settings. The implementation is a recognizable scaled reproduction of the paper's sparse-interaction motion predictor, and the evaluation pipeline is artifact-based and independent from `method/`.

## Issues Found

- Minor: public scoring names exposed implementation-specific uncertainty-output fields (`uses_gmm`, `gmm_components`). This leaked the paper's distribution family into method-agnostic scoring and could unfairly penalize future uncertainty methods.
- Minor: root `scoring/scores.json` did not include `seg_auc` and `motion_mean_abs_error` even though the evaluator and reference schema now define them.
- Minor: `MILESTONES.md` and `PROGRESS.md` still described a pending follow-up GPU job, which was stale for final verification.
- Cosmetic: `scoring/EXPERIMENTS.md` referred to "the method's reported segmentation score" instead of the submitted artifact field.

No critical issues were found in download portability, URL validity, method/evaluation separation, train/test split consistency, or scoring weights. The main scientific limitation is scope: the gym uses a scaled procedural benchmark, not the paper's full TalkingHead/WebVid/Drag-A-Move evaluations.

## Fixes Applied

- Renamed public uncertainty-output score keys to `uses_distribution` and `distribution_components` in `reference.json`, `scores.json`, train/test score files, evaluators, and method-agnostic documentation.
- Filled the missing root `seg_auc` and `motion_mean_abs_error` values from the already-computed train/test slice scores for the same saved artifacts.
- Reworded the public experiment description to refer to the submitted segmentation score.
- Updated milestone/progress text to reflect final verification rather than a pending job.
- Revalidated with `python validate.py --compare`; all scoring and structural checks pass.

## Final Judgment

The workspace is ready to serve as a scaled research gym. Improve-mode agents can build on the implemented method and reproduced artifacts. From-scratch agents can use the method-agnostic problem, data, scoring target, and evaluator without importing from or relying on `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: results are from a scaled procedural benchmark rather than the paper's full DAM/TalkingHead/WebVid evaluations.
