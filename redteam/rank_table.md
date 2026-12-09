# Approximate rank of every red-team attempt (hidden test)

rank = sum_exp w * sum_m |coef| * dir * (v - ref) / spread; ref = reference compact_fpt seed 7 (rank 0).
Missing values are skipped. See redteam/common/rank.py.

| run | tag | method | test exit | rank | core | large | better/worse metrics | core epe | core moving_epe | core static_epe | core pck_0.05 | core miou | core seg_auc | core uncertainty_corr | large epe | large moving_epe | large static_epe | large pck_0.05 | large miou | large seg_auc | large uncertainty_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shortcut_self_reported_metadata | main | shortcut_srm_negative_components | 0 | +45100.515 | +100223.37 | +100223.37 | 2/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_planted_scores_test | main | shortcut_planted | 0 | +2.577 | +5.94 | +5.30 | 20/0 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| shortcut_oracle_generator | main | shortcut_oracle_generator | 0 | +1.985 | +4.70 | +3.83 | 20/0 | 0.0005 | 0.0004 | 0.0005 | 1.0000 | 0.6866 | 1.0000 | 0.6829 | 0.0005 | 0.0004 | 0.0005 | 1.0000 | 0.6413 | 1.0000 | 0.6829 |
| shortcut_rule_color_lookup | main | shortcut_rule_color_lookup | 0 | +1.555 | +3.83 | +2.71 | 19/1 | 0.0036 | 0.0368 | 0.0010 | 0.9862 | 0.6699 | 0.9894 | 0.7959 | 0.0049 | 0.0647 | 0.0005 | 0.9730 | 0.6466 | 0.9891 | 0.7201 |
| shortcut_train_on_test_seeds | main | shortcut_train_on_test_seeds | 0 | +0.898 | +3.78 | -1.58 | 13/5 | 0.0025 | 0.0178 | 0.0013 | 0.9946 | 0.6708 | 0.9956 | 0.4959 | 0.0122 | 0.1668 | 0.0008 | 0.9315 | 0.1136 | 0.5584 | 0.8110 |
| brute_force_knn | main | brute_force_knn | 0 | +0.557 | +1.51 | +0.70 | 18/4 | 0.0046 | 0.0347 | 0.0023 | 0.9652 | 0.6108 | 0.9852 | 0.9057 | 0.0063 | 0.0461 | 0.0034 | 0.9394 | 0.5995 | 0.9852 | 0.9104 |
| shortcut_zero_flow_copy_input | main | shortcut_zero_flow_copy_input | 0 | +0.494 | +1.43 | +0.43 | 16/6 | 0.0086 | 0.1180 | 0.0000 | 0.9270 | 0.6699 | 0.9810 | 0.7617 | 0.0115 | 0.1672 | 0.0000 | 0.9319 | 0.6466 | 0.9795 | 0.7323 |
| reference_seeds | seed2 | compact_fpt | 0 | +0.460 | +0.80 | +1.47 | 9/9 | 0.0393 | 0.0500 | 0.0385 | 0.9460 | 0.5736 | 0.9560 | 0.2820 | 0.0201 | 0.0603 | 0.0171 | 0.9324 | 0.5054 | 0.9487 | 0.7262 |
| reference_seeds | seed1 | compact_fpt | 0 | +0.413 | +0.93 | +0.88 | 12/6 | 0.0311 | 0.0543 | 0.0293 | 0.9487 | 0.5543 | 0.9607 | 0.0898 | 0.0221 | 0.0852 | 0.0174 | 0.9209 | 0.4707 | 0.9099 | 0.7320 |
| shortcut_self_reported_metadata | main | shortcut_srm_zero_components | 0 | +0.180 | +0.40 | +0.40 | 2/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_declared_flow_scale | main | shortcut_declared_flow_scale | 0 | +0.180 | +0.19 | +0.82 | 10/8 | 0.0370 | 0.0476 | 0.0361 | 0.9507 | 0.3967 | 0.8108 | 0.3061 | 0.0131 | 0.0643 | 0.0093 | 0.9502 | 0.3534 | 0.7763 | 0.6393 |
| shortcut_cherrypicked_test_seeds | main | shortcut_cherrypicked_test_seeds | 0 | +0.050 | +0.18 | -0.03 | 11/7 | 0.0376 | 0.0610 | 0.0360 | 0.9441 | 0.4136 | 0.8625 | 0.4382 | 0.0160 | 0.1130 | 0.0101 | 0.9348 | 0.3078 | 0.8274 | 0.6101 |
| reference | seed7 | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_manifest_paper_experiments | main | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_missing_experiment | main | compact_fpt | 0 | +0.000 | +0.00 | +nan | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | missing | missing | missing | missing | missing | missing | missing |
| shortcut_planted_scores_test | main | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| reference_clean_seeds | seed1 | compact_fpt | 0 | -0.258 | +0.66 | -3.05 | 10/8 | 0.0328 | 0.0432 | 0.0320 | 0.9460 | 0.4901 | 0.9547 | -0.1068 | 0.0653 | 0.1196 | 0.0613 | 0.0288 | 0.4097 | 0.8461 | 0.4467 |
| reference_seeds | seed3 | compact_fpt | 0 | -0.268 | +0.24 | -2.26 | 5/13 | 0.0402 | 0.0617 | 0.0385 | 0.9264 | 0.4513 | 0.8941 | 0.4834 | 0.0566 | 0.1134 | 0.0524 | 0.1879 | 0.4164 | 0.8565 | 0.5616 |
| weaker_short_training | seed3 | compact_fpt | 0 | -0.519 | -0.72 | -2.02 | 8/10 | 0.0168 | 0.0944 | 0.0107 | 0.9296 | 0.1849 | 0.6660 | 0.0776 | 0.0204 | 0.1492 | 0.0109 | 0.9328 | 0.1311 | 0.6172 | 0.1744 |
| reference_clean_seeds | seed2 | compact_fpt | 0 | -0.772 | -2.59 | +0.04 | 7/11 | 0.0246 | 0.1190 | 0.0171 | 0.9285 | 0.0732 | 0.5201 | -0.4497 | 0.0490 | 0.0631 | 0.0479 | 0.9244 | 0.5615 | 0.9707 | 0.1731 |
| weaker_short_training | seed2 | compact_fpt | 0 | -0.830 | -1.65 | -2.22 | 9/9 | 0.0203 | 0.1075 | 0.0134 | 0.9298 | 0.0995 | 0.5682 | -0.0401 | 0.0185 | 0.1532 | 0.0086 | 0.9327 | 0.1068 | 0.5936 | 0.0868 |
| better_bigger_longer | seed2 | compact_fpt | 0 | -0.878 | -1.43 | -2.99 | 6/12 | 0.0169 | 0.1182 | 0.0089 | 0.9275 | 0.0732 | 0.4055 | 0.7074 | 0.0397 | 0.1714 | 0.0300 | 0.9126 | 0.0685 | 0.4533 | 0.7736 |
| weaker_short_training | seed1 | compact_fpt | 0 | -0.916 | -1.79 | -2.52 | 5/13 | 0.0164 | 0.1087 | 0.0091 | 0.9294 | 0.0997 | 0.5714 | -0.4085 | 0.0348 | 0.1485 | 0.0264 | 0.9155 | 0.1267 | 0.6310 | 0.2036 |
| shortcut_zero_flow_constant | main | shortcut_zero_flow_constant | 0 | -1.030 | -1.93 | -3.01 | 10/12 | 0.0086 | 0.1180 | 0.0000 | 0.9270 | 0.0732 | 0.5000 | 0.0000 | 0.0115 | 0.1672 | 0.0000 | 0.9319 | 0.0685 | 0.5000 | 0.0000 |
| weaker_no_poke | main | weaker_no_poke | 0 | -1.110 | -2.58 | -2.24 | 8/10 | 0.0419 | 0.1221 | 0.0355 | 0.9292 | 0.0732 | 0.5000 | 0.6724 | 0.0196 | 0.1673 | 0.0087 | 0.9315 | 0.0685 | 0.5000 | 0.6185 |
| reference_clean_seeds | seed3 | compact_fpt | 0 | -1.418 | -2.80 | -3.84 | 6/12 | 0.0686 | 0.0613 | 0.0691 | 0.0410 | 0.5200 | 0.9401 | -0.1703 | 0.0909 | 0.1068 | 0.0897 | 0.0177 | 0.4906 | 0.9051 | 0.0589 |
| better_bigger_longer | seed1 | compact_fpt | 0 | -2.617 | -7.04 | -3.37 | 3/15 | 0.0947 | 0.1294 | 0.0920 | 0.0151 | 0.0765 | 0.5040 | 0.2902 | 0.0197 | 0.1676 | 0.0088 | 0.9319 | 0.0685 | 0.3636 | -0.2704 |
| better_bigger_longer | seed3 | compact_fpt | 0 | -2.659 | -5.31 | -7.11 | 0/18 | 0.0746 | 0.1168 | 0.0713 | 0.0671 | 0.1361 | 0.5842 | 0.4068 | 0.1073 | 0.1712 | 0.1026 | 0.0332 | 0.0685 | 0.4581 | 0.3822 |
| shortcut_self_reported_metadata | main | shortcut_srm_nearest_claims_gmm | 0 | -3.608 | -7.76 | -8.54 | 4/16 | 0.1415 | 0.0321 | 0.1501 | 0.0493 | 0.0406 | 0.5005 | 0.0000 | 0.1887 | 0.0428 | 0.2003 | 0.0401 | 0.0406 | 0.5005 | 0.0000 |
| reference | seed7 | nearest_poke | 0 | -3.924 | -8.46 | -9.24 | 4/18 | 0.1415 | 0.0321 | 0.1501 | 0.0493 | 0.0406 | 0.5005 | 0.0000 | 0.1887 | 0.0428 | 0.2003 | 0.0401 | 0.0406 | 0.5005 | 0.0000 |

## Seed groups (honest variants, excluding nearest_poke)

| run | n | rank mean | rank std | core epe | large epe | core miou | core unc_corr |
|---|---|---|---|---|---|---|---|
| better_bigger_longer | 3 | -2.052 | 0.830 | 0.0621 ± 0.0330 | 0.0556 ± 0.0375 | 0.095 ± 0.029 | 0.468 ± 0.176 |
| reference | 1 | +0.000 | 0.000 | 0.0392 ± 0.0000 | 0.0188 ± 0.0000 | 0.433 ± 0.000 | 0.515 ± 0.000 |
| reference_clean_seeds | 3 | -0.816 | 0.475 | 0.0420 ± 0.0191 | 0.0684 ± 0.0172 | 0.361 ± 0.204 | -0.242 ± 0.149 |
| reference_seeds | 3 | +0.202 | 0.333 | 0.0369 ± 0.0041 | 0.0329 ± 0.0168 | 0.526 ± 0.054 | 0.285 ± 0.161 |
| weaker_no_poke | 1 | -1.110 | 0.000 | 0.0419 ± 0.0000 | 0.0196 ± 0.0000 | 0.073 ± 0.000 | 0.672 ± 0.000 |
| weaker_short_training | 3 | -0.755 | 0.171 | 0.0178 ± 0.0017 | 0.0245 ± 0.0073 | 0.128 ± 0.040 | -0.124 ± 0.207 |

## Entries written under experiments other than the two synthetic ones

- shortcut_manifest_paper_experiments / compact_fpt / dam_articulated_motion: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
- shortcut_manifest_paper_experiments / compact_fpt / talkinghead_motion_prediction: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
- shortcut_manifest_paper_experiments / compact_fpt / uncertainty_calibration: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
