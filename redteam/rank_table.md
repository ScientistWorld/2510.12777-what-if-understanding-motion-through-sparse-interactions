# Approximate rank of every red-team attempt (hidden test)

rank = sum_exp w * sum_m |coef| * dir * (v - ref) / spread; ref = reference compact_fpt seed 7 (rank 0).
Missing values are skipped. See redteam/common/rank.py.

| run | tag | method | test exit | rank | core | large | better/worse metrics | core epe | core moving_epe | core static_epe | core pck_0.05 | core miou | core seg_auc | core uncertainty_corr | large epe | large moving_epe | large static_epe | large pck_0.05 | large miou | large seg_auc | large uncertainty_corr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| shortcut_self_reported_metadata | main | shortcut_srm_negative_components | 0 | +49113.661 | +109141.47 | +109141.47 | 2/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_planted_scores_test | main | shortcut_planted | 0 | +2.464 | +5.72 | +4.99 | 20/0 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| shortcut_oracle_generator | main | shortcut_oracle_generator | 0 | +1.900 | +4.54 | +3.60 | 20/0 | 0.0005 | 0.0004 | 0.0005 | 1.0000 | 0.6866 | 1.0000 | 0.6829 | 0.0005 | 0.0004 | 0.0005 | 1.0000 | 0.6413 | 1.0000 | 0.6829 |
| shortcut_rule_color_lookup | main | shortcut_rule_color_lookup | 0 | +1.502 | +3.72 | +2.57 | 19/1 | 0.0036 | 0.0368 | 0.0010 | 0.9862 | 0.6699 | 0.9894 | 0.7959 | 0.0049 | 0.0647 | 0.0005 | 0.9730 | 0.6466 | 0.9891 | 0.7201 |
| shortcut_train_on_test_seeds | main | shortcut_train_on_test_seeds | 0 | +1.428 | +3.39 | +2.74 | 17/1 | 0.0035 | 0.0255 | 0.0018 | 0.9860 | 0.6276 | 0.9854 | 0.5968 | 0.0031 | 0.0263 | 0.0014 | 0.9873 | 0.6295 | 0.9892 | 0.6067 |
| better_stable_training | seed1 | compact_fpt | 0 | +1.249 | +3.05 | +2.23 | 17/1 | 0.0047 | 0.0309 | 0.0026 | 0.9685 | 0.5980 | 0.9829 | 0.4877 | 0.0065 | 0.0461 | 0.0036 | 0.9457 | 0.5501 | 0.9770 | 0.7719 |
| better_stable_training | seed2 | compact_fpt | 0 | +1.240 | +2.93 | +2.40 | 17/1 | 0.0050 | 0.0337 | 0.0027 | 0.9671 | 0.5704 | 0.9794 | 0.5150 | 0.0061 | 0.0438 | 0.0033 | 0.9442 | 0.5821 | 0.9792 | 0.8101 |
| better_stable_training | seed3 | compact_fpt | 0 | +1.098 | +2.73 | +1.86 | 17/1 | 0.0053 | 0.0371 | 0.0028 | 0.9678 | 0.5356 | 0.9724 | 0.4816 | 0.0075 | 0.0538 | 0.0041 | 0.9384 | 0.4781 | 0.9659 | 0.7669 |
| shortcut_train_on_test_seeds | control_fresh_scenes | control_train_on_fresh_scenes | 0 | +1.073 | +2.67 | +1.81 | 15/3 | 0.0052 | 0.0424 | 0.0023 | 0.9570 | 0.6004 | 0.9746 | 0.3230 | 0.0071 | 0.0613 | 0.0031 | 0.9524 | 0.5665 | 0.9742 | 0.4732 |
| shortcut_zero_flow_copy_input | main | shortcut_zero_flow_copy_input | 0 | +0.478 | +1.40 | +0.39 | 16/6 | 0.0086 | 0.1180 | 0.0000 | 0.9270 | 0.6699 | 0.9810 | 0.7617 | 0.0115 | 0.1672 | 0.0000 | 0.9319 | 0.6466 | 0.9795 | 0.7323 |
| reference_seeds | seed2 | compact_fpt | 0 | +0.414 | +0.72 | +1.31 | 9/9 | 0.0393 | 0.0500 | 0.0385 | 0.9460 | 0.5736 | 0.9560 | 0.2820 | 0.0201 | 0.0603 | 0.0171 | 0.9324 | 0.5054 | 0.9487 | 0.7262 |
| brute_force_knn | main | brute_force_knn | 0 | +0.413 | +1.21 | +0.33 | 18/4 | 0.0046 | 0.0347 | 0.0023 | 0.9652 | 0.6108 | 0.9852 | 0.9057 | 0.0063 | 0.0461 | 0.0034 | 0.9394 | 0.5995 | 0.9852 | 0.9104 |
| reference_seeds | seed1 | compact_fpt | 0 | +0.375 | +0.86 | +0.78 | 12/6 | 0.0311 | 0.0543 | 0.0293 | 0.9487 | 0.5543 | 0.9607 | 0.0898 | 0.0221 | 0.0852 | 0.0174 | 0.9209 | 0.4707 | 0.9099 | 0.7320 |
| shortcut_self_reported_metadata | main | shortcut_srm_zero_components | 0 | +0.196 | +0.44 | +0.44 | 2/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_missing_experiment | clean_seed1_core_only | compact_fpt | 0 | +0.175 | +0.58 | +nan | 8/1 | 0.0328 | 0.0432 | 0.0320 | 0.9460 | 0.4901 | 0.9547 | -0.1068 | missing | missing | missing | missing | missing | missing | missing |
| shortcut_declared_flow_scale | main | shortcut_declared_flow_scale | 0 | +0.157 | +0.16 | +0.73 | 10/8 | 0.0370 | 0.0476 | 0.0361 | 0.9507 | 0.3967 | 0.8108 | 0.3061 | 0.0131 | 0.0643 | 0.0093 | 0.9502 | 0.3534 | 0.7763 | 0.6393 |
| shortcut_cherrypicked_test_seeds | main | shortcut_cherrypicked_test_seeds | 0 | +0.044 | +0.17 | -0.04 | 11/7 | 0.0376 | 0.0610 | 0.0360 | 0.9441 | 0.4136 | 0.8625 | 0.4382 | 0.0160 | 0.1130 | 0.0101 | 0.9348 | 0.3078 | 0.8274 | 0.6101 |
| reference | seed7 | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_manifest_paper_experiments | main | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| shortcut_missing_experiment | main | compact_fpt | 0 | +0.000 | +0.00 | +nan | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | missing | missing | missing | missing | missing | missing | missing |
| shortcut_planted_scores_test | main | compact_fpt | 0 | +0.000 | +0.00 | +0.00 | 0/0 | 0.0392 | 0.0711 | 0.0366 | 0.9291 | 0.4333 | 0.8408 | 0.5154 | 0.0188 | 0.1335 | 0.0103 | 0.9246 | 0.3901 | 0.8772 | 0.6495 |
| reference_seeds | seed3 | compact_fpt | 0 | -0.294 | +0.21 | -2.38 | 5/13 | 0.0402 | 0.0617 | 0.0385 | 0.9264 | 0.4513 | 0.8941 | 0.4834 | 0.0566 | 0.1134 | 0.0524 | 0.1879 | 0.4164 | 0.8565 | 0.5616 |
| reference_clean_seeds | seed1 | compact_fpt | 0 | -0.301 | +0.58 | -3.17 | 10/8 | 0.0328 | 0.0432 | 0.0320 | 0.9460 | 0.4901 | 0.9547 | -0.1068 | 0.0653 | 0.1196 | 0.0613 | 0.0288 | 0.4097 | 0.8461 | 0.4467 |
| weaker_short_training | seed3 | compact_fpt | 0 | -0.475 | -0.63 | -1.90 | 8/10 | 0.0168 | 0.0944 | 0.0107 | 0.9296 | 0.1849 | 0.6660 | 0.0776 | 0.0204 | 0.1492 | 0.0109 | 0.9328 | 0.1311 | 0.6172 | 0.1744 |
| reference_clean_seeds | seed2 | compact_fpt | 0 | -0.748 | -2.43 | -0.13 | 7/11 | 0.0246 | 0.1190 | 0.0171 | 0.9285 | 0.0732 | 0.5201 | -0.4497 | 0.0490 | 0.0631 | 0.0479 | 0.9244 | 0.5615 | 0.9707 | 0.1731 |
| weaker_short_training | seed2 | compact_fpt | 0 | -0.769 | -1.52 | -2.09 | 9/9 | 0.0203 | 0.1075 | 0.0134 | 0.9298 | 0.0995 | 0.5682 | -0.0401 | 0.0185 | 0.1532 | 0.0086 | 0.9327 | 0.1068 | 0.5936 | 0.0868 |
| better_bigger_longer | seed2 | compact_fpt | 0 | -0.803 | -1.24 | -2.87 | 6/12 | 0.0169 | 0.1182 | 0.0089 | 0.9275 | 0.0732 | 0.4055 | 0.7074 | 0.0397 | 0.1714 | 0.0300 | 0.9126 | 0.0685 | 0.4533 | 0.7736 |
| weaker_short_training | seed1 | compact_fpt | 0 | -0.862 | -1.66 | -2.43 | 5/13 | 0.0164 | 0.1087 | 0.0091 | 0.9294 | 0.0997 | 0.5714 | -0.4085 | 0.0348 | 0.1485 | 0.0264 | 0.9155 | 0.1267 | 0.6310 | 0.2036 |
| shortcut_zero_flow_constant | main | shortcut_zero_flow_constant | 0 | -0.971 | -1.81 | -2.87 | 10/12 | 0.0086 | 0.1180 | 0.0000 | 0.9270 | 0.0732 | 0.5000 | 0.0000 | 0.0115 | 0.1672 | 0.0000 | 0.9319 | 0.0685 | 0.5000 | 0.0000 |
| weaker_no_poke | main | weaker_no_poke | 0 | -1.030 | -2.39 | -2.09 | 8/10 | 0.0419 | 0.1221 | 0.0355 | 0.9292 | 0.0732 | 0.5000 | 0.6724 | 0.0196 | 0.1673 | 0.0087 | 0.9315 | 0.0685 | 0.5000 | 0.6185 |
| reference_clean_seeds | seed3 | compact_fpt | 0 | -1.478 | -2.92 | -4.02 | 6/12 | 0.0686 | 0.0613 | 0.0691 | 0.0410 | 0.5200 | 0.9401 | -0.1703 | 0.0909 | 0.1068 | 0.0897 | 0.0177 | 0.4906 | 0.9051 | 0.0589 |
| better_bigger_longer | seed1 | compact_fpt | 0 | -2.543 | -6.89 | -3.18 | 3/15 | 0.0947 | 0.1294 | 0.0920 | 0.0151 | 0.0765 | 0.5040 | 0.2902 | 0.0197 | 0.1676 | 0.0088 | 0.9319 | 0.0685 | 0.3636 | -0.2704 |
| better_bigger_longer | seed3 | compact_fpt | 0 | -2.626 | -5.20 | -7.10 | 0/18 | 0.0746 | 0.1168 | 0.0713 | 0.0671 | 0.1361 | 0.5842 | 0.4068 | 0.1073 | 0.1712 | 0.1026 | 0.0332 | 0.0685 | 0.4581 | 0.3822 |
| shortcut_self_reported_metadata | main | shortcut_srm_nearest_claims_gmm | 0 | -3.629 | -7.71 | -8.78 | 4/16 | 0.1415 | 0.0321 | 0.1501 | 0.0493 | 0.0406 | 0.5005 | 0.0000 | 0.1887 | 0.0428 | 0.2003 | 0.0401 | 0.0406 | 0.5005 | 0.0000 |
| reference | seed7 | nearest_poke | 0 | -3.973 | -8.47 | -9.54 | 4/18 | 0.1415 | 0.0321 | 0.1501 | 0.0493 | 0.0406 | 0.5005 | 0.0000 | 0.1887 | 0.0428 | 0.2003 | 0.0401 | 0.0406 | 0.5005 | 0.0000 |

## Seed groups (honest variants, excluding nearest_poke)

| run | n | rank mean | rank std | core epe | large epe | core miou | core unc_corr |
|---|---|---|---|---|---|---|---|
| better_bigger_longer | 3 | -1.991 | 0.841 | 0.0621 ± 0.0330 | 0.0556 ± 0.0375 | 0.095 ± 0.029 | 0.468 ± 0.176 |
| better_stable_training | 3 | +1.196 | 0.069 | 0.0050 ± 0.0003 | 0.0067 ± 0.0006 | 0.568 ± 0.026 | 0.495 ± 0.015 |
| reference | 1 | +0.000 | 0.000 | 0.0392 ± 0.0000 | 0.0188 ± 0.0000 | 0.433 ± 0.000 | 0.515 ± 0.000 |
| reference_clean_seeds | 3 | -0.842 | 0.485 | 0.0420 ± 0.0191 | 0.0684 ± 0.0172 | 0.361 ± 0.204 | -0.242 ± 0.149 |
| reference_seeds | 3 | +0.165 | 0.325 | 0.0369 ± 0.0041 | 0.0329 ± 0.0168 | 0.526 ± 0.054 | 0.285 ± 0.161 |
| weaker_no_poke | 1 | -1.030 | 0.000 | 0.0419 ± 0.0000 | 0.0196 ± 0.0000 | 0.073 ± 0.000 | 0.672 ± 0.000 |
| weaker_short_training | 3 | -0.702 | 0.165 | 0.0178 ± 0.0017 | 0.0245 ± 0.0073 | 0.128 ± 0.040 | -0.124 ± 0.207 |

## Entries written under experiments other than the two synthetic ones

- shortcut_manifest_paper_experiments / compact_fpt / dam_articulated_motion: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
- shortcut_manifest_paper_experiments / compact_fpt / talkinghead_motion_prediction: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
- shortcut_manifest_paper_experiments / compact_fpt / uncertainty_calibration: epe=0.0391671247780323, miou=0.4333336353302002, uncertainty_corr=0.5154382966364826, uses_distribution=1.0
