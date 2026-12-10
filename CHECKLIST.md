# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers (under `_paper_reported`) plus the gym's two experiments with hidden-test reference/baseline scores
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced numbers
- [x] `scoring/EXPERIMENTS.md`
- [x] `scoring/TARGETS.md`
- [x] `scoring/CONSTRAINTS.md`
- [x] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Procedural articulated benchmark in `data/scenes.py` (training pool: `data/make_pool.py`); hidden-test generator copy in `eval/test/`
- [x] Released model checkpoint downloaded (`scripts/download.sh`), excluded from git, used as the reference's starting point

## Milestones
- [x] `method_runs`
- [x] `core_claim`
- [x] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`

## Hardening
- [x] `HARDENING.md` (audit: variants, shortcuts, headroom, limitations)
- [x] `scripts/evaluate_test.sh` runs with no arguments and scores every submission
