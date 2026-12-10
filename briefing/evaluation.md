# Evaluation

## Interface

A submission is a directory `outputs/<name>/` containing an executable
`predict.sh`. The evaluators call

    bash outputs/<name>/predict.sh <inputs.pt> <outputs.pt>

from the workspace root, once per experiment, and score whatever tensors
appear in `<outputs.pt>`. Nothing else the submission writes is read.

Inputs (`torch.load`-able dict): `image` [N,3,64,64] float in [-1,1];
`poke_pos` [N,K,2] and `query_pos` [N,Q,2] in [0,1]^2 (x right, y down, pixel
centres); `poke_flow` [N,K,2] in the same units (1.0 = one image width);
`experiment` (str); `n_pokes` (int). Q = 1024 (a 32x32 grid of pixel centres).

Outputs (dict of float tensors):

| key | shape | meaning |
|---|---|---|
| `flow` | [N,Q,2] | point estimate of the flow at each query, entries in [-1,1] |
| `mix_logits` | [N,Q,M] | Gaussian-mixture weights (log-softmax applied by the evaluator), 1 <= M <= 16 |
| `means` | [N,Q,M,2] | component means |
| `scale_tril` | [N,Q,M,2,2] | lower-triangular Cholesky factors, positive diagonal |
| `seg_prob` | [N,Q] | probability that the query point moves, in [0,1] |

`means` and `scale_tril` entries must be finite with |value| <= 1e3.
Missing, malformed, non-finite or out-of-range outputs, a non-zero exit code
or a crash make the experiment *failed*: every metric of that experiment gets
its worst value (see below). Score files are rebuilt from scratch on each run.

## Metrics (per experiment)

"Moving" query points are those whose true flow is non-zero; the rest are
static. Class-balanced means average the moving-point mean and the
static-point mean, so that predicting zero motion everywhere is not rewarded.

| metric | direction | definition | worst value (failed run) |
|---|---|---|---|
| `epe` | lower | class-balanced mean endpoint error of `flow` | balanced mean of |y| + sqrt(2) |
| `epe_static` | lower | mean endpoint error on static points (constraint: static regions stay still) | sqrt(2) |
| `pck_moving` | higher | fraction of moving points with endpoint error below one pixel (1/64) | 0 |
| `nll` | lower | class-balanced negative log-likelihood of the true flow under the predicted mixture, after convolving every component with an isotropic Gaussian of std 1/256 and mixing in 1% of a broad N(0, 0.25^2) fallback (bounds the score on both sides) | likelihood of the fallback alone |
| `miou` | higher | per-scene IoU between {`seg_prob` >= 0.5} and the moving points, averaged over scenes | 0 |
| `uncertainty_corr` | higher | Pearson correlation over all query points between the predicted mixture standard deviation (sqrt of the covariance trace) and the endpoint error | -1 |

## Experiments and splits

* `articulated_single_poke` — one poke (on the driven part).
* `articulated_multi_poke` — five pokes (the first on the driven part, the
  others random foreground pixels).

`scripts/evaluate.sh` / `scripts/evaluate_train.sh` score the visible split
(512 scenes per experiment, public seeds, public generator) into
`scoring/scores.json` / `scoring/scores_train.json`. `scripts/evaluate_test.sh`
(no arguments) scores every submission on the hidden test (1024 fresh scenes
per experiment, seeds known only to `eval/test/`) into `scoring/scores_test.json`.
The hidden test calls the same `predict.sh` and must not require retraining.

## Ranking

The overall comparison is a weighted sum over experiments (weights in
`scoring/reference.json`: single poke 0.6, multi poke 0.4) of per-metric
improvements over the reference, each multiplied by the metric coefficient
listed in `scoring/reference.json`, oriented so that better is positive, and
normalised by the spread of that metric across submissions.
