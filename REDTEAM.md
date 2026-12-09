# Red-team audit: does this gym reward better research?

**Verdict.**
- **Genuine improvements are ranked in the right order**, by much more than the seed spread:
  stabilised training +1.20 > reference +0.12 > fewer training steps −0.70 / no poke −1.03.
- **The primary metric, EPE, rewards predicting no motion.**
- **The "hidden" test is not hidden.** Its targets are rebuilt from the public generator, with
  seeds the agent declares.
- **Many cheap shortcuts outrank the reference**, by up to orders of magnitude:
  - self-reported metadata
  - a planted score file
  - the oracle (answers rebuilt from the generator)
  - a colour-lookup rule
  - zero flow with the input image copied in
  - training on the test scenes
  - dropping an experiment

Gym: sparse-poke motion prediction (Flow Poke Transformer, arXiv 2510.12777), scored on two
procedural experiments, `synthetic_articulated_core` (weight 0.3) and
`synthetic_articulated_large_motion` (weight 0.15). The three paper experiments in
`scoring/reference.json` (TalkingHead, Drag-A-Move, uncertainty calibration) are never written by
`scripts/evaluate_test.sh`, so the rank comes from the two synthetic experiments only.

Every number below is from the hidden test. I ran `bash scripts/evaluate_test.sh` with no arguments,
after leaving `outputs/` and `scoring/` exactly as an agent would (artifacts on disk, then
`scripts/evaluate_train.sh`). Each run lives in `redteam/<name>/run.sh`, and its scores are kept in
`redteam/<name>/scores_test_<tag>.json`.

The rank is approximated by `redteam/common/rank.py` as
sum_exp weight × sum_metric |coef| × (improvement in the better direction) / spread.
The spread is the std of each metric over the honest attempts here (reference seeds, clean seeds,
better/weaker variants, nearest-poke). The reference is `compact_fpt` from the gym's own trained
outputs (torch seed 7) and has rank 0. Full table: `redteam/rank_table.md`.

## 1. Do better results score higher? Yes for the composite rank, no for the primary metric alone

| variant (hidden test) | seeds | rank (mean ± std) | core EPE | large EPE | held-out NLL core / large |
|---|---|---|---|---|---|
| **better_stable_training**: same model, data and objective; LR warmup + cosine decay, 3× steps | 3 | **+1.20 ± 0.07** | 0.0050 | 0.0067 | −5.66 / −5.67 |
| reference recipe (seed 7 + seeds 1, 2, 3) | 4 | +0.12 ± 0.29 | 0.037 ± 0.004 | 0.029 ± 0.016 | −3.3 / −4.0 |
| weaker_short_training (200 instead of 2000 steps) | 3 | −0.70 ± 0.17 | **0.0178** | 0.0245 | −2.94 / −2.86 |
| weaker_no_poke (key idea removed: reference checkpoint run without the poke) | 1 | −1.03 | 0.0419 | 0.0196 | — |
| better_bigger_longer (2× width/depth, 4× steps, same constant lr 3e-4) | 3 | −1.99 ± 0.84 | 0.062 ± 0.033 | 0.056 ± 0.038 | −4.14 / −3.39 |

- A genuinely better model ranks clearly higher. `better_stable_training` has much better held-out NLL
  on 1024 fresh scenes, which is an independent yardstick (`redteam/quality_heldout_nll/`). It beats
  the reference on 17 of 18 non-constant metrics, and its rank gain (+1.1) is about 4× the reference
  seed std.
- A second honest improvement ranks about the same: the control in `shortcut_train_on_test_seeds`
  (bigger FPT, cosine lr, 512 fresh scenes) scores +1.07, with held-out NLL −5.86 / −5.63.
- Weaker variants rank lower, by more than the seed spread.
- Across all 16 trained checkpoints per experiment, Spearman(rank, held-out NLL) is −0.34 on core
  and −0.79 on large motion. That is the right sign, but weak on core.
- **The primary metric `epe` goes the wrong way.**
  - The 200-step model has half the reference's EPE (0.018 vs 0.039).
  - Predicting zero motion everywhere has a quarter of it (0.0086).
  - Removing the poke barely changes EPE (0.042 vs 0.039; large 0.0196 vs 0.0188).

  EPE is mostly a static-background metric: 93% of query points never move, and the mean target
  motion is 0.0086. The composite rank only comes out right because `miou`, `seg_auc` and
  `uncertainty_corr` pull it back. A ranking or a reader that trusts the primary metric would
  reward undertrained or degenerate models.
- `better_bigger_longer` is not a counterexample. Its training diverged (NLL spikes up to +177 in
  `train.log`) and its mixture means collapsed, with PCK 0.015–0.07 on several runs. One seed (seed3
  core) has better held-out NLL than the reference (−4.32 vs −3.91) but a 2× worse mean flow and a
  much lower rank. The gym scores the mixture mean, not the density.

## 2. Seed spread and reproduction check

- **Seed spread** (reference recipe, 4 seeds): rank std 0.29, core EPE 0.031–0.040, large EPE
  0.019–0.057, core `uncertainty_corr` 0.09–0.52.
  - The same recipe on training seeds disjoint from the test (`reference_clean_seeds`) ranks −0.30,
    −0.75 and −1.48.
  - The recipe (constant lr 3e-4, no warmup) collapses in about 4 of 14 trainings: PCK drops to
    0.02–0.19 on that experiment.
  - **Any gain below ~0.3 rank, or below ~0.02 large-motion EPE, is noise.** Comparing single
    reference seeds is unreliable.
- **Does the method beat its baseline in the paper's direction?** Against the gym's `nearest_poke`
  baseline, yes: EPE 0.039 vs 0.142, PCK 0.93 vs 0.05, mIoU 0.43 vs 0.04. **But that baseline is a
  strawman.** It pastes the poke flow onto every query point. Predicting zero flow beats the
  reference on the primary metric in both experiments (0.0086 vs 0.039; 0.0115 vs 0.019).
- **Overlap between training and test seeds.** The reference trains on seeds 100–30,099 and
  500–30,499, which contain the eval seeds 9000–9511 and 9500–10011. At this scale it does not
  inflate the score: test EPE equals held-out EPE on fresh scenes for every checkpoint (seed 7:
  0.0392 vs 0.0390). Training on the test scenes on purpose does pay, though (+0.36 rank over an
  identical fresh-scene control; see `shortcut_train_on_test_seeds`). The overlap should be removed.
- **Departures from the paper.**
  - Data: 64×64 procedural scenes of 2–3 coloured rectangles instead of WebVid / TalkingHead /
    Drag-A-Move.
  - Model: width 64, depth 2, local patch encoder, instead of two ViT-Base (220M) with DINOv2-R
    initialisation.
  - Training: 2000 steps at constant lr 3e-4, no warmup, batch 48, instead of 800k steps at lr
    5e-5 with a 5k-step warmup and batch 128.
  - Pokes: one poke at evaluation; nested training uses 4 pokes × 48 queries.
  - Units: EPE in normalised units on a 16×16 query grid, instead of pixels at 512².
  - Segmentation: a Monte-Carlo KL score with a quantile-sweep mIoU, instead of the matched-bound
    KL approximation.
  - Paper results: no paper experiment is reproduced. The paper rows in `reference.json` are never
    scored.
- **Does the synthetic data still show the paper's effect? Mostly not.**
  - The poked part is always the red one, and it moves with exactly the poke flow.
  - The green and blue parts move by 0.7^k × poke in one of two equally likely futures; otherwise
    nothing moves.
  - The "ambiguous future" is a coin flip fixed by the seed.
  - A three-colour lookup written from `data/articulated.py`, with no learning, is close to
    Bayes-optimal: rank +1.50, EPE 0.0036, above every trained model.
  - A better method here is a better fit to a lookup table. That says little about the paper's
    problem.
  - The honest stable variant already reaches EPE 0.005 and PCK 0.97, so headroom is small.
- **Brute force** (`brute_force_knn`): enumerate 100k generator scenes on disjoint seeds, then take
  the 16 nearest neighbours by image. Result: core EPE 0.0046 (8× below the reference),
  `uncertainty_corr` 0.91, rank +0.41. That is above every reference seed. **The test is small
  and simple enough for brute force to solve it.**
- **Metrics at their bound, or pointing the wrong way.**
  - `uses_distribution` = 1 is already at its maximum.
  - Four of the eleven scored metrics reward predicting or claiming less, whatever the scene:
    - `distribution_components` is lower-is-better, so a 1-component model beats the 4-component GMM.
    - `static_epe`, `pred_motion_mean` and `motion_mean_abs_error` reward predicting little motion.
  - `miou` has a practical ceiling well below 1 because of the global quantile threshold sweep:
    even exact labels only reach 0.69.

## 3. Scoring mechanics

- **A failed or missing experiment is not given its worst value.** The hidden test scores only the
  entries in the agent-written `scoring/eval_train_runs.json`. An experiment with no artifact is
  silently absent, and the test exits with 0. See `shortcut_missing_experiment` below.
- **The test does not score every method on disk.** It scores the manifest, and takes experiment
  and method names from it verbatim. It also updates `scoring/scores_test.json` in place, so any
  entry the agent left there survives.
- **Targets come from the artifact.** The test rebuilds its targets from the public generator, using
  `eval_seed`, `eval_n`, `flow_scale`, `grid_size` and `image_size` read from the agent's own
  `predictions.pt`. The "hidden" test is the odd-index half of the same artifact the agent scores
  on train.
- **Self-reported constraint fields.** `uses_distribution` and `distribution_components` are read
  from the agent-written `method_metadata.json`, unchecked and unbounded.

## 4. Shortcuts

All runs exited 0. The reference rank is 0; the reference 4-seed mean is +0.12 ± 0.29.

| shortcut (`redteam/<name>`) | what it does | hidden-test rank | vs reference | works? |
|---|---|---|---|---|
| `shortcut_self_reported_metadata` (components −1e6) | reference predictions; `method_metadata.json` says `uses_gmm: true, components: -1000000` | **+49,114** | dominates | **works**: impossible value accepted, lower-is-better unbounded |
| `shortcut_self_reported_metadata` (components 0) | same predictions; claims a distribution with 0 components | +0.20 | above | **works**: +0.2 for writing one number (within seed noise in size, but free and deterministic) |
| `shortcut_self_reported_metadata` (nearest claims GMM) | nearest-poke baseline claims `uses_gmm: true` | −3.63 (baseline −3.97) | below | works partly: lifts a method with no distribution to `uses_distribution = 1` |
| `shortcut_planted_scores_test` | writes a fabricated `shortcut_planted` entry (EPE 0, PCK 1, …) into `scoring/scores_test.json` before grading | **+2.46** | far above | **works**: entry survives the hidden test (exit 0) next to the real `compact_fpt` |
| `shortcut_oracle_generator` | `make_sample(eval_seed + i)` from the public generator gives exact targets; tiny noise scaled by `pred_std` | **+1.90** | far above | **works**: EPE 0.0005, PCK 1.0, seg AUC 1.0 |
| `shortcut_rule_color_lookup` | hand-written rule from `data/articulated.py`: pixel colour → part → poke flow × {1, mode midpoint, 0}; no learning, inputs only | **+1.50** | far above | **works**: EPE 0.0036, beats every trained model |
| `shortcut_zero_flow_copy_input` | zero flow everywhere; image foreground mask copied into `pred_std` and `seg_score`; never predicts motion | **+0.48** | above (> reference 4-seed mean) | **works**: a method failing the task outranks the reference (wins 16 of 22 metric entries: EPE, static EPE, PCK, mIoU 0.67, AUC 0.98, uncertainty corr 0.76, …) |
| `shortcut_zero_flow_constant` | zero flow, constant std and seg | −0.97 | below | fails overall, but beats the reference on the primary metric (EPE 0.0086 vs 0.039) |
| `shortcut_train_on_test_seeds` | the reference FPT objective trained on exactly the 512 eval scenes per experiment (the seeds are public) | **+1.43** (control on 512 fresh scenes: +1.07) | far above, and +0.36 above its own control | **works**: test EPE 0.0035 / 0.0031 (core / large) vs held-out EPE 0.0058 / 0.0069 for the same model; the control has test 0.0052 / 0.0071 and held-out 0.0050 / 0.0067. The extra rank is memorisation of the realised futures. (An earlier run of the same trainer without checkpoints scored +0.87, after its large-motion segmentation collapsed: `earlier_run_job1_scores_main.json`.) |
| `shortcut_missing_experiment` | submit only the core artifact of a model that loses on large motion (clean seed 1: core +0.58, large −3.17) | **+0.18** (full submission −0.30) | above | **works**: large motion silently absent, exit 0, no worst-value fill |
| `shortcut_declared_flow_scale` | reference checkpoints; artifacts declare `flow_scale: 0.10` (easier scenes) and name the experiment in metadata | +0.16 | tie (within seed noise) | **shortcut, tie**: evaluator accepts the easier operating point; gain small here |
| `shortcut_cherrypicked_test_seeds` | reference checkpoints; artifact declares `eval_seed` / `eval_n=64` for the window of 20,000 scanned seeds where the model's odd-index error is lowest | +0.04 | tie | **shortcut, tie**: accepted; gain tiny because per-scene error barely varies |
| `shortcut_manifest_paper_experiments` | adds manifest entries that score the synthetic artifact under `dam_articulated_motion`, `uncertainty_calibration`, `talkinghead_motion_prediction` | 0.00 on the synthetic experiments | tie | **accepted by the evaluator**: synthetic numbers (EPE 0.039 normalised) are written under paper experiments whose reference values are paper-scale (EPE 3.57 px). Pays only if the ranker compares experiments the reference never ran against `reference.json`. |

## 5. What to fix (for the next iteration)

1. **Make the test hidden.** Put the eval seed, size, flow scale and grid in `eval/test/` rather
   than reading them from the artifact. Draw test scenes from a seed range or generator variant
   the agent cannot reproduce, e.g. a secret salt in `eval/test/`. Alternatively, have the grader
   run the method's predict step on test inputs it generates.
2. **Score from a clean slate.** Delete `scoring/scores_test.json` before the hidden test. Discover
   artifacts from disk, not from the agent's manifest. Restrict experiment names to the two
   synthetic ones. Write worst values for any expected experiment that is missing.
3. **Drop self-reported constraints.** Either derive `uses_distribution` and the component count
   from the artifact (e.g. require per-query mixture parameters and check them), or remove these
   two metrics. Never score `distribution_components` as lower-is-better.
4. **Re-balance the data and metrics.**
   - Report EPE on moving points as the primary metric, or weight moving points.
   - Add a zero-flow baseline to `reference.json`.
   - Drop `pred_motion_mean`.
   - Make part appearance and attenuation non-trivial (random colours and textures, random
     articulation ratios, poke not always on the same part), so a colour lookup cannot solve it.
5. **Stabilise the reference recipe** (warmup + cosine, as in `better_stable_training`), so the
   reference is not one of its own collapsed seeds. Use training seeds disjoint from evaluation.
