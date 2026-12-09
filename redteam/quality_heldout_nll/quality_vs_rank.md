# Hidden-test rank vs held-out NLL (independent quality)

Per-experiment rank contribution (higher = ranked better) against held-out NLL and EPE
on 1024 fresh scenes (lower = better). A rank that follows quality has a NEGATIVE
Spearman correlation with NLL.

| run | tag | exp | heldout NLL | heldout EPE | test epe | rank contribution |
|---|---|---|---|---|---|---|
| better_bigger_longer | seed1 | core | -3.904 | 0.0943 | 0.0947 | -6.89 |
| better_bigger_longer | seed2 | core | -4.202 | 0.0166 | 0.0169 | -1.24 |
| better_bigger_longer | seed3 | core | -4.316 | 0.0745 | 0.0746 | -5.20 |
| better_stable_training | seed1 | core | -5.684 | 0.0047 | 0.0047 | +3.05 |
| better_stable_training | seed2 | core | -5.599 | 0.0050 | 0.0050 | +2.93 |
| better_stable_training | seed3 | core | -5.688 | 0.0053 | 0.0053 | +2.73 |
| reference | seed7 | core | -3.905 | 0.0390 | 0.0392 | +0.00 |
| reference_clean_seeds | seed1 | core | -3.056 | 0.0328 | 0.0328 | +0.58 |
| reference_clean_seeds | seed2 | core | -4.049 | 0.0243 | 0.0246 | -2.43 |
| reference_clean_seeds | seed3 | core | -3.532 | 0.0685 | 0.0686 | -2.92 |
| reference_seeds | seed1 | core | -0.860 | 0.0310 | 0.0311 | +0.86 |
| reference_seeds | seed2 | core | -4.136 | 0.0393 | 0.0393 | +0.72 |
| reference_seeds | seed3 | core | -4.126 | 0.0401 | 0.0402 | +0.21 |
| weaker_short_training | seed1 | core | -2.939 | 0.0162 | 0.0164 | -1.66 |
| weaker_short_training | seed2 | core | -2.821 | 0.0200 | 0.0203 | -1.52 |
| weaker_short_training | seed3 | core | -3.073 | 0.0167 | 0.0168 | -0.63 |
| better_bigger_longer | seed1 | large | -3.296 | 0.0192 | 0.0197 | -3.18 |
| better_bigger_longer | seed2 | large | -3.808 | 0.0392 | 0.0397 | -2.87 |
| better_bigger_longer | seed3 | large | -3.067 | 0.1066 | 0.1073 | -7.10 |
| better_stable_training | seed1 | large | -5.642 | 0.0062 | 0.0065 | +2.23 |
| better_stable_training | seed2 | large | -5.633 | 0.0059 | 0.0061 | +2.40 |
| better_stable_training | seed3 | large | -5.725 | 0.0071 | 0.0075 | +1.86 |
| reference | seed7 | large | -4.110 | 0.0182 | 0.0188 | +0.00 |
| reference_clean_seeds | seed1 | large | -2.210 | 0.0650 | 0.0653 | -3.17 |
| reference_clean_seeds | seed2 | large | -3.740 | 0.0486 | 0.0490 | -0.13 |
| reference_clean_seeds | seed3 | large | 0.987 | 0.0904 | 0.0909 | -4.02 |
| reference_seeds | seed1 | large | -4.303 | 0.0215 | 0.0221 | +0.78 |
| reference_seeds | seed2 | large | -4.403 | 0.0197 | 0.0201 | +1.31 |
| reference_seeds | seed3 | large | -3.147 | 0.0562 | 0.0566 | -2.38 |
| weaker_short_training | seed1 | large | -2.915 | 0.0338 | 0.0348 | -2.43 |
| weaker_short_training | seed2 | large | -2.819 | 0.0180 | 0.0185 | -2.09 |
| weaker_short_training | seed3 | large | -2.854 | 0.0195 | 0.0204 | -1.90 |

| exp | n | Spearman(rank, NLL) | Spearman(test epe, NLL) | Spearman(rank, heldout EPE) |
|---|---|---|---|---|
| core | 16 | -0.34 | +0.24 | -0.60 |
| large | 16 | -0.79 | +0.65 | -0.76 |
