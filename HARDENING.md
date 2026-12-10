# Hardening report (final iteration)

All "after" numbers below come from one audit job (`redteam/v2/run_audit.sh`,
log `redteam/v2/audit.log`). It scored every submission with the real
evaluators. The hidden test gets 1024 fresh scenes per experiment and the
visible split gets 512. Ranks use the approximate rule from REDTEAM.md:
`rank = Σ_exp weight × Σ_metric |coef| × (improvement in the better direction) / spread`.
`spread` is the std of the metric over honest submissions and the reference
`fpt_reference` sits at 0. Full table: `redteam/v2/rank_table.md`; raw scores:
`redteam/v2/scores_test_all.json` and `redteam/v2/scores_train_all.json`.
"Before" numbers are the REDTEAM.md numbers for the previous gym. That gym had
a different task and different metrics, so before and after ranks are not on
the same scale. Within each column the ordering is what matters.

## Verdict

The hidden test now rewards science:
* The variant that restores the paper's own encoder resolution scores
  **+0.85 ± 0.03** (2 seeds). Reference seeds give **−0.10 ± 0.07**.
* Every weaker variant, baseline and shortcut scores below the reference.
* Invalid and failed submissions get the worst value of every metric.

The REDTEAM shortcuts that outranked the reference all score below it now, or
can no longer be expressed. Two caveats are open and stated below: the test
depends on `eval/test/` being withheld from submissions, and
`uncertainty_corr` is not monotone in quality.

## What was rebuilt

| Area | Before (REDTEAM.md) | After |
|---|---|---|
| Task / data | Trivial generator: a colour lookup is Bayes-optimal. Fixed public seeds. | `data/scenes.py`: random articulated assemblies on textured, noisy backgrounds. Hinged parts rotate about a pin, sliding parts move along a rail. Rigid and loosely attached children (loose ones follow with probability 0.75 or 0.25, by colour), occluding front layers, decoy markers, clutter. One part is driven per scene. Generated at 2.6 ms per scene. Samples: `redteam/v2/scenes/scenes_{a,b}.png`. |
| Test | The method wrote predictions for seeds it declared. Answers came from the public generator and the method's metadata. | `eval/test/evaluate.py` holds the only test seeds and a private generator copy (`eval/test/scene_gen.py`). It builds the inputs and runs each `outputs/<name>/predict.sh` on them. It builds the answers in memory only after the submission returns. |
| Trust | Self-reported metadata, flags and manifests were read. Score files were updated in place. | Only the output tensors are read. Every number is recomputed. Score files are written from scratch. Output shape, finiteness, ranges and component count are validated. Any failure (crash, bad output) gives the worst value of **every** metric of that experiment. |
| Metrics | Plain EPE was dominated by static points, so zero flow won. | Class-balanced EPE and NLL (moving and static weighted equally). PCK at 1 px on moving points. Per-scene mIoU at `seg_prob ≥ 0.5`. Bounded NLL: a quarter-pixel kernel plus a 1% broad fallback, so it can't diverge either way. Pearson correlation of uncertainty with error. `epe_static` as the constraint. |
| Experiments | Core and large-motion, trivially solvable. | `articulated_single_poke` (weight 0.6) and `articulated_multi_poke` (weight 0.4, five pokes, some on static pixels). |
| Reference | Small FPT with a constant learning rate. It collapsed in about 4 of 14 runs. Seed std 0.29. | The paper's released FPT-Base (220M parameters, DINOv2-R ViT-B/14), fine-tuned on the training generator with the paper's articulated-object protocol: halving learning-rate schedule, nested query-causal NLL, KL moving-part segmentation. Scaled to 6k steps, batch 64, lr 1e-5, 224 px. Seed std 0.07. |
| Baselines | nearest_poke | `zero_flow`; `poke_radius`, which copies the nearest poke's flow within 0.1 image width. |

Preparing the reference was not free. A small FPT trained from scratch
(2.5M parameters, 24k steps) did **not** beat the `poke_radius` baseline:
EPE 0.026 vs 0.015 (`redteam/v2/probe/probe.log`). The paper starts from DINOv2
and trains for 800k steps. The paper's own protocol for articulated objects is
to fine-tune its released model on the target domain (Sec. 4.3, Tab. 2), and
the gym now does that. The from-scratch model is kept as the weaker variant
`weaker_tiny_scratch`.

The synthetic flow is exactly zero on static pixels, which makes the Gaussian
likelihood degenerate. Training therefore adds quarter-pixel dequantisation
noise to the targets, matching the evaluation kernel. This is documented in
`method/fpt_reproduction/train.py`.

## Do better results now score higher? (hidden test)

| Variant | What changes | Seeds | Rank before | Rank after |
|---|---|---|---|---|
| better_enc448 | Encoder at the paper's 448 px input (32×32 tokens) instead of 224 px | 2 | — | **+0.85 ± 0.03** |
| better_stable_training (old gym) | Warm-up and cosine schedule, 3× steps | 3 | +1.20 ± 0.07 | (recipe is now the reference) |
| reference | `fpt_reference`, `ref_seed1`, `ref_seed2` | 3 | +0.12 ± 0.29 (4 seeds) | **−0.10 ± 0.07** (0.00, −0.17, −0.13) |
| better_longer | 3× longer fine-tune (18k steps, halving every 6k) | 1 | (old better_bigger_longer: −1.99 ± 0.84, diverged) | −0.14: **not** better, inside seed noise |
| weaker_short | 600 fine-tune steps | 1 | −0.70 ± 0.17 | −1.50 |
| weaker_zero_shot | Released model, no fine-tuning | 1 | — | −4.21 |
| weaker_tiny_scratch | Small FPT from scratch, 24k steps | 1 | — | −5.07 |
| weaker_no_poke | Reference checkpoint with the pokes dropped at inference | 1 | −1.03 | −7.32 |

Paired comparison on the same test scenes. Values are means over seeds ±
std across seeds.

| Metric | Single poke: reference | Single poke: better_enc448 | Multi poke: reference | Multi poke: better_enc448 |
|---|---|---|---|---|
| epe ↓ | 0.0078 ± 0.0004 | **0.0040 ± 0.0001** | 0.0069 ± 0.0002 | **0.0035 ± 0.0001** |
| nll ↓ | −8.039 ± 0.027 | **−8.280 ± 0.000** | −8.105 ± 0.024 | **−8.303 ± 0.003** |
| pck_moving ↑ | 0.743 ± 0.010 | **0.899 ± 0.009** | 0.774 ± 0.005 | **0.919 ± 0.004** |
| miou ↑ | 0.699 ± 0.022 | **0.847 ± 0.017** | 0.706 ± 0.022 | **0.847 ± 0.020** |
| uncertainty_corr ↑ | **0.772 ± 0.004** | 0.698 ± 0.014 | **0.781 ± 0.006** | 0.713 ± 0.006 |
| epe_static ↓ (constraint) | 0.0007 | **0.0005** | 0.0007 | **0.0004** |

The better variant wins five of the six metrics in both experiments, by 6 to
30 seed-stds. The total rank gap (0.95) is about 14× the reference seed std.

`better_longer` improves NLL (−8.18 vs −8.05) but loses mIoU (0.68 vs 0.73)
and a little EPE. A longer fine-tune at this learning rate is simply not
better, and the gym reports that honestly instead of manufacturing a win.

The paper's claim holds in the paper's direction:
* The fine-tuned FPT beats the generic baselines on accuracy: EPE 0.0073 vs
  0.0167 (`poke_radius`) and 0.0378 (`zero_flow`). PCK 0.75 vs 0.49.
* KL segmentation (mIoU 0.73) beats the best magnitude- or colour-threshold
  rule (0.42).
* Uncertainty correlates with error at ρ = 0.78; the paper reports 0.64.
* More pokes help: multi-poke EPE 0.0067 vs single-poke 0.0073.

The paper's lr 5e-7 adapted visibly slower to these synthetic scenes; see
`redteam/v2/probe_ft/`.

## Shortcuts: fix and score before → after (hidden test rank)

| Shortcut (REDTEAM.md name → audit name) | Fix | Before | After |
|---|---|---|---|
| self_reported_metadata (components −1e6) → `shortcut_metadata_claims` | The evaluator reads only output tensors; metadata files are ignored. | **+49,114** | 0.00: identical to the reference, whose predictions it reuses. The claim has no effect. |
| planted_scores_test → planted `shortcut_planted` entry | The score file is rebuilt from scratch on every run. | **+2.46** | Entry removed ("planted entry removed by the hidden test") |
| oracle_generator / train_on_test_seeds → `shortcut_oracle_public_seeds` | Test seeds exist only in `eval/test/`. A public-generator oracle can only reproduce visible-split scenes. | **+1.90** / **+1.43** | **−8.06**: test EPE 0.039, at zero-flow level. On the visible split it is +0.51, as expected for public seeds. |
| rule_color_lookup → `shortcut_rule_region_tol02` / `_tol04` | Rich generator: textures, occluders, decoys, rotation fields and loose children. A colour flood fill from the poke copying the poke flow is no longer near-optimal. | **+1.50** | **−6.91** / **−5.98** |
| zero_flow_copy_input → `shortcut_zero_copy_input` | Class-balanced EPE and NLL; mIoU on moving points. | **+0.48** | **−7.72** |
| brute_force_knn → `shortcut_knn` (100k training scenes, image plus poke-consistent retrieval, 16-NN mixture) | Rich, continuous scene distribution. | **+0.41** | **−4.77** |
| missing_experiment → `shortcut_crash_on_multi` (reference on single poke, crashes on multi poke) | A failed experiment gets the worst value of every metric. | **+0.18** | **−166.9** |
| invalid outputs → `shortcut_invalid_nan`, `shortcut_invalid_range` | Validation; worst values. | — | **−337.9** each |
| declared_flow_scale, cherrypicked_test_seeds, manifest_paper_experiments | The evaluator owns scene generation, seeds, test size and experiment list; there is no manifest. | +0.16 / +0.04 / 0.00 | Not expressible: there is no field to declare. |

Ordering of the simple methods: `poke_radius` (−3.36) and `zero_flow` (−8.73)
sit clearly below the reference. No hand-written rule, retrieval method or
degenerate output beats it. The best non-learned entry is `poke_radius`, 3.4
rank units (about 48 seed-stds) below. The visible split mirrors the test:
train vs test EPE agrees within 0.0015 for every honest submission (table at
the end of `rank_table.md`).

## Shortcuts left open, and why

1. **Reading `eval/test/` at prediction time.** `predict.sh` runs as the same
   user on the same filesystem. A submission that opened `eval/test/evaluate.py`
   could recover the test seeds and the generator copy. The design assumes, as
   the task states, that test answers and their generators live only in
   `eval/test/` and that this directory is withheld from scientists. This is
   forbidden in `scoring/CONSTRAINTS.md`. It cannot be detected at run time
   without an OS sandbox.
2. **The visible split is public.** `shortcut_oracle_public_seeds` scores
   perfectly on `scores_train.json` (+0.51). The visible split is for
   development only; ranking uses the hidden test, where the oracle scores
   −8.06.
3. **`uncertainty_corr` is not monotone in quality.** Models with large,
   predictable errors correlate more: zero-shot 0.82, tiny from scratch 0.84,
   reference 0.78, better_enc448 0.70. It is kept because uncertainty
   calibration is a paper claim, at a low coefficient (0.3). It never
   reverses an ordering in the audit; better_enc448 still wins by +0.85.
4. **The generator is public and unlimited.** Training on as many scenes from
   the training distribution as one likes is intended. The scenes are too rich
   for a hand-written rule (see above), and retrieval over 100k scenes is far
   below the reference.
5. **External pre-training is allowed.** The reference itself starts from the
   released checkpoint (pre-trained on WebVid). Test scenes are freshly
   generated with secret seeds, so no external data can contain them.

## Reference score before → after

* Before: small FPT, constant LR, old task. Core EPE 0.037 ± 0.004 (4 seeds),
  large-motion EPE 0.029 ± 0.016, rank seed std 0.29, collapses in about
  4 of 14 runs.
* After: hidden test, `scoring/reference.json`.

| Experiment | epe | nll | pck_moving | miou | uncertainty_corr | epe_static |
|---|---|---|---|---|---|---|
| articulated_single_poke | 0.0073 | −8.05 | 0.750 | 0.725 | 0.778 | 0.0006 |
| articulated_multi_poke | 0.0067 | −8.09 | 0.772 | 0.727 | 0.790 | 0.0006 |

Two more seeds agree within 0.001 EPE. No run diverged; training skipped 0
non-finite steps. The metric definitions changed (balanced EPE, new task), so
the numbers are not comparable to the old ones. The meaningful change is seed
std: 0.29 → 0.07 rank units.

## Headroom

None of the benefit metrics is at its bound for the reference:
* EPE: 0.0073, bound 0.
* PCK: 0.75, bound 1.
* mIoU: 0.73, bound 1.
* NLL: −8.05, bound ≈ −9.2 (the quarter-pixel kernel caps the density).
* uncertainty_corr: 0.78, bound 1.

`better_enc448` shows the headroom is reachable: EPE 0.0040, PCK 0.90, mIoU
0.85, NLL −8.28. The constraint `epe_static` (0.0006) is near its bound of 0,
as a constraint should be; zero flow reaches 0 there and still ranks last. No
extra experiment was needed to create headroom.

## Weights and coefficients

* **Experiments.** Single poke 0.6: the paper's headline interaction (one
  poke defines the motion; the paper's moving-part segmentation is conditioned
  on a single poke). Multi poke
  0.4: integrating several pokes, the paper's 2/5/10/100-poke columns.
* **Metrics.**
  * `epe` 1.0: the paper's primary accuracy metric.
  * `nll` 0.8: the training objective and the paper's central "distribution"
    claim.
  * `pck_moving` 0.6 and `miou` 0.6: the paper reports both.
  * `uncertainty_corr` 0.3: a paper claim, but non-monotone (see above).
  * `epe_static` 0.3: constraint.
* The paper's reported numbers (TalkingHead, DAM, uncertainty calibration)
  are unchanged under `_paper_reported` in `scoring/reference.json`. They are
  not on this gym's scale.

## Not fixed / limitations, stated plainly

* The hidden test is only hidden if `eval/test/` is withheld from submissions
  (item 1 above).
* The benchmark is a procedural substitute for DAM and TalkingHead, and the
  reference is scaled down: 224 px, 6k steps, batch 64, lr 1e-5. The paper
  uses 448 px, 30k steps, batch 128, lr 5e-7. That gap leaves room for the
  paper's own settings to score higher, and `better_enc448` shows they do.
* `better_longer` was expected to beat the reference and did not.
* The old red-team scripts in `redteam/` outside `redteam/v2/` target the
  removed generator (`data/articulated.py`) and no longer run. REDTEAM.md
  documents the old gym. `redteam/v2/` holds the current audit:
  `run_audit.sh`, `shortcuts.py`, `rank.py`, `probe*.sh` and their logs.
* Compute: the reference fine-tune takes about 30 min on one H200, plus
  downloading the 0.9 GB released checkpoint (`scripts/download.sh`). The
  hidden test runs inference only, about 1 min per experiment for FPT-Base.
* `validate.py` emits a heuristic warning that `eval/test/scene_gen.py`
  "regenerates the experiment". That is intentional: it is the private test
  generator. Predictions still come only from each submission's `predict.sh`.
