# Joules per token — analysis report

Runs: 441 (441 valid) | metric: `j_per_output_token` | GPUs: ['a6000', 'l40', 'l40s'] | vLLM: ['0.30.0+cu129'] | harness commits: ['3767e1a', '4033d5c', '6a9905f']

Validity: trace vs counter within 5%, all requests exact, window >= min duration. Excluded runs: 0. Decode runs with effective concurrency < 0.9 x batch: 0.


## Q1 — factor ratios (worst / best J/token, other factors fixed)

| factor | model | count | median | min | max |
|---|---|---|---|---|---|
| batch | granite-3.3-8b | 7 | 18.14 | 15.36 | 26.05 |
| batch | llama-3-8b | 6 | 22.1 | 18.99 | 27.71 |
| gpu | granite-3.3-8b | 11 | 1.22 | 1.099 | 1.25 |
| gpu | llama-3-8b | 10 | 1.148 | 1.056 | 1.216 |
| precision | granite-3.3-8b | 15 | 1.658 | 1.377 | 2.983 |
| precision | llama-3-8b | 15 | 1.533 | 1.24 | 1.761 |

Full table with per-cell propagated uncertainty: `factor_ratios.csv`.

## Q1 — GPU vs RTX A6000 (same model, precision, batch)

| gpu | precision | count | median | min | max |
|---|---|---|---|---|---|
| l40 | bf16 | 10 | 0.8763 | 0.8221 | 0.9822 |
| l40 | fp8 | 10 | 0.8668 | 0.8284 | 0.9045 |
| l40s | bf16 | 10 | 0.8779 | 0.8054 | 0.9473 |
| l40s | fp8 | 10 | 0.8434 | 0.8006 | 0.8815 |
| l40s | int4 | 1 | 0.8002 | 0.8002 | 0.8002 |

## Q1 — Shapley split, baseline RTX A6000 · BF16 · batch 1 → target

`*_factor` = multiplicative J/token reduction attributed to that factor; their product equals `total_ratio`. Only targets whose 8 corner configurations were all measured appear.

| model | target | j_baseline | j_target | total_ratio | gpu_factor | precision_factor | batch_factor | gpu_share_of_log | precision_share_of_log | batch_share_of_log |
|---|---|---|---|---|---|---|---|---|---|---|
| llama-3-8b | ('l40s', 'fp8', 64) | 6.952 | 0.1753 | 39.64 | 1.125 | 1.512 | 23.3 | 0.03201 | 0.1124 | 0.8556 |
| granite-3.3-8b | ('l40s', 'fp8', 64) | 7.642 | 0.194 | 39.39 | 1.198 | 1.539 | 21.37 | 0.04916 | 0.1173 | 0.8335 |
| llama-3-8b | ('l40', 'fp8', 64) | 6.952 | 0.1829 | 38 | 1.118 | 1.507 | 22.56 | 0.03058 | 0.1127 | 0.8567 |
| granite-3.3-8b | ('l40', 'fp8', 64) | 7.642 | 0.2056 | 37.17 | 1.151 | 1.541 | 20.96 | 0.03886 | 0.1196 | 0.8415 |
| granite-3.3-8b | ('l40s', 'fp8', 28) | 7.642 | 0.2621 | 29.16 | 1.201 | 1.61 | 15.08 | 0.05429 | 0.1412 | 0.8045 |
| llama-3-8b | ('l40s', 'fp8', 28) | 6.952 | 0.2435 | 28.55 | 1.12 | 1.6 | 15.92 | 0.03391 | 0.1403 | 0.8258 |
| granite-3.3-8b | ('l40', 'fp8', 28) | 7.642 | 0.2729 | 28 | 1.157 | 1.632 | 14.83 | 0.04375 | 0.147 | 0.8093 |
| llama-3-8b | ('l40', 'fp8', 28) | 6.952 | 0.2491 | 27.91 | 1.123 | 1.599 | 15.55 | 0.03472 | 0.141 | 0.8243 |
| granite-3.3-8b | ('l40s', 'fp8', 16) | 7.642 | 0.3443 | 22.19 | 1.223 | 1.647 | 11.01 | 0.06506 | 0.1611 | 0.7739 |
| granite-3.3-8b | ('l40', 'fp8', 16) | 7.642 | 0.3563 | 21.45 | 1.185 | 1.662 | 10.89 | 0.0554 | 0.1657 | 0.7789 |
| llama-3-8b | ('l40s', 'fp8', 16) | 6.952 | 0.3273 | 21.24 | 1.141 | 1.643 | 11.33 | 0.04329 | 0.1625 | 0.7942 |
| llama-3-8b | ('l40', 'fp8', 16) | 6.952 | 0.334 | 20.81 | 1.15 | 1.627 | 11.12 | 0.04613 | 0.1603 | 0.7936 |
| granite-3.3-8b | ('l40s', 'fp8', 4) | 7.642 | 1 | 7.64 | 1.217 | 1.715 | 3.661 | 0.09665 | 0.2652 | 0.6382 |
| granite-3.3-8b | ('l40', 'fp8', 4) | 7.642 | 1.015 | 7.53 | 1.192 | 1.725 | 3.661 | 0.08714 | 0.27 | 0.6428 |
| llama-3-8b | ('l40s', 'fp8', 4) | 6.952 | 0.9736 | 7.14 | 1.142 | 1.698 | 3.684 | 0.06733 | 0.2694 | 0.6633 |
| llama-3-8b | ('l40', 'fp8', 4) | 6.952 | 0.978 | 7.108 | 1.161 | 1.676 | 3.652 | 0.07622 | 0.2633 | 0.6604 |

## Q1 — main-effects log-linear fit (R² = 0.996)

| term | multiplier_vs_reference |
|---|---|
| intercept | 6.93 |
| model_llama-3-8b | 0.919 |
| gpu_l40 | 0.874 |
| gpu_l40s | 0.8455 |
| precision_fp8 | 0.6497 |
| precision_int4 | 0.42 |
| batch_16 | 0.09233 |
| batch_28 | 0.06805 |
| batch_4 | 0.2754 |
| batch_64 | 0.04797 |

## E5 — INT4 with 8-bit vs 16-bit KV cache

| gpu | model | batch | j_int4_kv16 | j_int4_kv8 | j_bf16 | kv8_over_kv16 | weights_effect_bf16_over_int4kv16 |
|---|---|---|---|---|---|---|---|
| l40s | granite-3.3-8b | 1 | 2.023 | 2.119 | 6.322 | 1.047 | 3.125 |
| l40s | granite-3.3-8b | 4 | 0.6157 |  | 1.634 |  | 2.655 |
| l40s | granite-3.3-8b | 16 | 0.2646 |  | 0.5298 |  | 2.002 |
| l40s | granite-3.3-8b | 28 | 0.2252 |  | 0.3906 |  | 1.735 |
| l40s | granite-3.3-8b | 64 | 0.1848 |  | 0.2671 |  | 1.445 |
| l40s | llama-3-8b | 1 | 2.18 |  | 6.192 |  | 2.84 |
| l40s | llama-3-8b | 4 | 0.6318 |  | 1.581 |  | 2.503 |
| l40s | llama-3-8b | 16 | 0.2578 |  | 0.507 |  | 1.967 |
| l40s | llama-3-8b | 28 | 0.2113 |  | 0.3664 |  | 1.734 |
| l40s | llama-3-8b | 64 | 0.1659 |  | 0.2354 |  | 1.419 |

## FlashInfer build check (A6000 INT4: node-JIT vs AOT kernels, same version)

| gpu | model | precision | phase | batch | n_jit | n_aot | mean_jit | mean_aot | aot_over_jit | cell_cv |
|---|---|---|---|---|---|---|---|---|---|---|
| a6000 | granite-3.3-8b | int4 | decode | 4 | 2 | 1 | 0.753 | 0.7542 | 1.002 | 0.0009274 |

## Batch limits from KV-cache capacity

| gpu | model | precision | max_batch_fits | skipped_batches |
|---|---|---|---|---|
| a6000 | granite-3.3-8b | bf16 | 83 | [] |
| a6000 | granite-3.3-8b | fp8 | 107 | [] |
| a6000 | granite-3.3-8b | int4 | 236 | [] |
| a6000 | llama-3-8b | bf16 | 105 | [] |
| a6000 | llama-3-8b | fp8 | 130 | [] |
| l40 | granite-3.3-8b | bf16 | 74 | [] |
| l40 | granite-3.3-8b | fp8 | 98 | [] |
| l40 | llama-3-8b | bf16 | 93 | [] |
| l40 | llama-3-8b | fp8 | 118 | [] |
| l40s | granite-3.3-8b | bf16 | 74 | [] |
| l40s | granite-3.3-8b | fp8 | 98 | [] |
| l40s | granite-3.3-8b | int4-kv16 | 110 | [] |
| l40s | granite-3.3-8b | int4 | 220 | [] |
| l40s | llama-3-8b | bf16 | 94 | [] |
| l40s | llama-3-8b | fp8 | 119 | [] |
| l40s | llama-3-8b | int4-kv16 | 133 | [] |

## Decode-phase table

| gpu | model | precision | batch | n_reps | J | j_per_output_token_std | J_cv | output_tok_per_s_mean | mean_power_w_mean | tpot_mean_s_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| a6000 | granite-3.3-8b | bf16 | 1 | 3 | 7.642 | 0.004459 | 0.0005834 | 39.12 | 298.9 | 0.02542 |
| a6000 | granite-3.3-8b | bf16 | 4 | 3 | 2.029 | 0.002631 | 0.001297 | 147.2 | 298.8 | 0.02666 |
| a6000 | granite-3.3-8b | bf16 | 16 | 3 | 0.6388 | 0.000753 | 0.001179 | 467.9 | 298.9 | 0.03246 |
| a6000 | granite-3.3-8b | bf16 | 28 | 3 | 0.4413 | 0.0002344 | 0.0005312 | 677.5 | 299 | 0.03878 |
| a6000 | granite-3.3-8b | bf16 | 64 | 3 | 0.2934 | 0.0003921 | 0.001336 | 1019 | 298.9 | 0.05834 |
| a6000 | granite-3.3-8b | fp8 | 1 | 3 | 4.294 | 0.02413 | 0.005619 | 69.41 | 298.1 | 0.01426 |
| a6000 | granite-3.3-8b | fp8 | 4 | 3 | 1.212 | 0.002551 | 0.002104 | 246.2 | 298.5 | 0.01574 |
| a6000 | granite-3.3-8b | fp8 | 16 | 3 | 0.4301 | 0.0007452 | 0.001733 | 694.8 | 298.8 | 0.02131 |
| a6000 | granite-3.3-8b | fp8 | 28 | 3 | 0.3199 | 0.0007005 | 0.00219 | 934.8 | 299 | 0.02745 |
| a6000 | granite-3.3-8b | fp8 | 64 | 3 | 0.2383 | 0.0002866 | 0.001203 | 1255 | 299.2 | 0.0469 |
| a6000 | granite-3.3-8b | int4 | 1 | 2 | 2.648 | 0.02647 | 0.009996 | 111.9 | 296.3 | 0.008778 |
| a6000 | granite-3.3-8b | int4 | 4 | 3 | 0.7534 | 0.0006987 | 0.0009274 | 395.8 | 298.2 | 0.009577 |
| a6000 | granite-3.3-8b | int4 | 16 | 2 | 0.2736 | 0.0002555 | 0.0009339 | 1091 | 298.5 | 0.01285 |
| a6000 | granite-3.3-8b | int4 | 28 | 2 | 0.214 | 0.000131 | 0.0006119 | 1395 | 298.5 | 0.01755 |
| a6000 | granite-3.3-8b | int4 | 64 | 3 | 0.1724 | 0.0002645 | 0.001534 | 1729 | 298.1 | 0.03308 |
| a6000 | llama-3-8b | bf16 | 1 | 3 | 6.952 | 0.03867 | 0.005563 | 42.87 | 298 | 0.0232 |
| a6000 | llama-3-8b | bf16 | 4 | 3 | 1.884 | 0.0006254 | 0.0003319 | 158.6 | 298.9 | 0.02477 |
| a6000 | llama-3-8b | bf16 | 16 | 3 | 0.5822 | 0.0002818 | 0.0004841 | 513.4 | 298.9 | 0.02966 |
| a6000 | llama-3-8b | bf16 | 28 | 3 | 0.3867 | 0.0002847 | 0.0007362 | 772.9 | 298.9 | 0.03407 |
| a6000 | llama-3-8b | bf16 | 64 | 3 | 0.2509 | 0.0001208 | 0.0004814 | 1191 | 298.9 | 0.05017 |
| a6000 | llama-3-8b | fp8 | 1 | 3 | 3.989 | 0.01876 | 0.004703 | 74.74 | 298.1 | 0.01325 |
| a6000 | llama-3-8b | fp8 | 4 | 3 | 1.109 | 0.004063 | 0.003662 | 268.2 | 297.6 | 0.01447 |
| a6000 | llama-3-8b | fp8 | 16 | 3 | 0.3798 | 0.0003924 | 0.001033 | 786.8 | 298.8 | 0.01884 |
| a6000 | llama-3-8b | fp8 | 28 | 3 | 0.2787 | 0.0002266 | 0.000813 | 1074 | 299.2 | 0.02392 |
| a6000 | llama-3-8b | fp8 | 64 | 3 | 0.2022 | 0.0001885 | 0.0009322 | 1478 | 299 | 0.03976 |
| l40 | granite-3.3-8b | bf16 | 1 | 3 | 6.474 | 0.007338 | 0.001134 | 42.32 | 274 | 0.02348 |
| l40 | granite-3.3-8b | bf16 | 4 | 3 | 1.683 | 0.01475 | 0.008766 | 152 | 255.9 | 0.02579 |
| l40 | granite-3.3-8b | bf16 | 16 | 3 | 0.5611 | 0.0009515 | 0.001696 | 493.5 | 276.9 | 0.03049 |
| l40 | granite-3.3-8b | bf16 | 28 | 3 | 0.4222 | 0.0007834 | 0.001856 | 681.6 | 287.8 | 0.03821 |
| l40 | granite-3.3-8b | bf16 | 64 | 3 | 0.2835 | 0.001171 | 0.004132 | 1050 | 297.6 | 0.05594 |
| l40 | granite-3.3-8b | fp8 | 1 | 3 | 3.583 | 0.05246 | 0.01464 | 63.31 | 226.9 | 0.01572 |
| l40 | granite-3.3-8b | fp8 | 4 | 3 | 1.015 | 0.01222 | 0.01204 | 228.2 | 231.6 | 0.01727 |
| l40 | granite-3.3-8b | fp8 | 16 | 3 | 0.3563 | 0.003065 | 0.008602 | 698.1 | 248.7 | 0.02192 |
| l40 | granite-3.3-8b | fp8 | 28 | 3 | 0.2729 | 0.0007494 | 0.002746 | 967 | 263.9 | 0.02748 |
| l40 | granite-3.3-8b | fp8 | 64 | 3 | 0.2056 | 0.001043 | 0.005071 | 1396 | 286.9 | 0.04337 |
| l40 | llama-3-8b | bf16 | 1 | 3 | 5.952 | 0.1243 | 0.02088 | 46.4 | 276.2 | 0.02143 |
| l40 | llama-3-8b | bf16 | 4 | 3 | 1.549 | 0.002167 | 0.001399 | 168.7 | 261.3 | 0.02325 |
| l40 | llama-3-8b | bf16 | 16 | 3 | 0.5089 | 0.00142 | 0.002791 | 554.1 | 282 | 0.02718 |
| l40 | llama-3-8b | bf16 | 28 | 3 | 0.379 | 0.0029 | 0.007652 | 774 | 293.3 | 0.03367 |
| l40 | llama-3-8b | bf16 | 64 | 3 | 0.2464 | 0.0001391 | 0.0005644 | 1213 | 298.9 | 0.04868 |
| l40 | llama-3-8b | fp8 | 1 | 2 | 3.474 | 0.1111 | 0.03198 | 68.29 | 237.2 | 0.01458 |
| l40 | llama-3-8b | fp8 | 4 | 3 | 0.978 | 0.007206 | 0.007368 | 250.9 | 245.3 | 0.01571 |
| l40 | llama-3-8b | fp8 | 16 | 3 | 0.334 | 0.001596 | 0.004779 | 780.9 | 260.8 | 0.01957 |
| l40 | llama-3-8b | fp8 | 28 | 3 | 0.2491 | 0.0004181 | 0.001678 | 1098 | 273.5 | 0.02415 |
| l40 | llama-3-8b | fp8 | 64 | 3 | 0.1829 | 0.0002336 | 0.001277 | 1623 | 296.9 | 0.03717 |
| l40s | granite-3.3-8b | bf16 | 1 | 3 | 6.322 | 0.0619 | 0.009791 | 42.54 | 269 | 0.02344 |
| l40s | granite-3.3-8b | bf16 | 4 | 3 | 1.634 | 0.01126 | 0.006887 | 154.7 | 252.8 | 0.02559 |
| l40s | granite-3.3-8b | bf16 | 16 | 3 | 0.5298 | 0.004028 | 0.007603 | 515.8 | 273.3 | 0.02997 |
| l40s | granite-3.3-8b | bf16 | 28 | 3 | 0.3906 | 0.002699 | 0.006909 | 743.3 | 290.3 | 0.03614 |
| l40s | granite-3.3-8b | bf16 | 64 | 3 | 0.2671 | 0.001102 | 0.004125 | 1174 | 313.5 | 0.05199 |
| l40s | granite-3.3-8b | fp8 | 1 | 3 | 3.52 | 0.0322 | 0.009146 | 64.21 | 226 | 0.01552 |
| l40s | granite-3.3-8b | fp8 | 4 | 3 | 1 | 0.004748 | 0.004746 | 234.1 | 234.2 | 0.01689 |
| l40s | granite-3.3-8b | fp8 | 16 | 3 | 0.3443 | 0.001054 | 0.003062 | 721.5 | 248.4 | 0.02145 |
| l40s | granite-3.3-8b | fp8 | 28 | 3 | 0.2621 | 0.001429 | 0.005451 | 1006 | 263.6 | 0.02678 |
| l40s | granite-3.3-8b | fp8 | 64 | 3 | 0.194 | 0.002615 | 0.01348 | 1479 | 286.9 | 0.04151 |
| l40s | granite-3.3-8b | int4 | 1 | 1 | 2.119 |  |  | 120.8 | 255.9 | 0.008206 |
| l40s | granite-3.3-8b | int4-kv16 | 1 | 3 | 2.023 | 0.01661 | 0.008208 | 127.8 | 258.6 | 0.007748 |
| l40s | granite-3.3-8b | int4-kv16 | 4 | 3 | 0.6157 | 0.001442 | 0.002341 | 428.2 | 263.6 | 0.00908 |
| l40s | granite-3.3-8b | int4-kv16 | 16 | 3 | 0.2646 | 0.002538 | 0.00959 | 1102 | 291.5 | 0.01358 |
| l40s | granite-3.3-8b | int4-kv16 | 28 | 3 | 0.2252 | 0.002225 | 0.009883 | 1379 | 310.5 | 0.01893 |
| l40s | granite-3.3-8b | int4-kv16 | 64 | 3 | 0.1848 | 0.001133 | 0.00613 | 1716 | 317.2 | 0.03513 |
| l40s | llama-3-8b | bf16 | 1 | 3 | 6.192 | 0.04076 | 0.006583 | 46.58 | 288.4 | 0.02141 |
| l40s | llama-3-8b | bf16 | 4 | 3 | 1.581 | 0.01396 | 0.008824 | 171.5 | 271.2 | 0.02309 |
| l40s | llama-3-8b | bf16 | 16 | 3 | 0.507 | 0.005416 | 0.01068 | 578.8 | 293.4 | 0.02675 |
| l40s | llama-3-8b | bf16 | 28 | 3 | 0.3664 | 0.002837 | 0.007743 | 844.8 | 309.5 | 0.03184 |
| l40s | llama-3-8b | bf16 | 64 | 3 | 0.2354 | 0.001956 | 0.008311 | 1358 | 319.6 | 0.045 |
| l40s | llama-3-8b | fp8 | 1 | 3 | 3.516 | 0.04048 | 0.01151 | 68.72 | 241.6 | 0.01451 |
| l40s | llama-3-8b | fp8 | 4 | 3 | 0.9736 | 0.003511 | 0.003606 | 253.3 | 246.6 | 0.01561 |
| l40s | llama-3-8b | fp8 | 16 | 3 | 0.3273 | 0.001505 | 0.004599 | 801.5 | 262.3 | 0.01933 |
| l40s | llama-3-8b | fp8 | 28 | 3 | 0.2435 | 0.00123 | 0.005052 | 1137 | 276.8 | 0.02371 |
| l40s | llama-3-8b | fp8 | 64 | 3 | 0.1753 | 0.000633 | 0.00361 | 1725 | 302.5 | 0.03566 |
| l40s | llama-3-8b | int4-kv16 | 1 | 2 | 2.18 | 0.00516 | 0.002367 | 129.5 | 282.3 | 0.007657 |
| l40s | llama-3-8b | int4-kv16 | 4 | 3 | 0.6318 | 0.003556 | 0.005629 | 448.8 | 283.6 | 0.008685 |
| l40s | llama-3-8b | int4-kv16 | 16 | 3 | 0.2578 | 0.002914 | 0.0113 | 1214 | 313 | 0.01237 |
| l40s | llama-3-8b | int4-kv16 | 28 | 3 | 0.2113 | 0.00128 | 0.006061 | 1563 | 330.2 | 0.01675 |
| l40s | llama-3-8b | int4-kv16 | 64 | 3 | 0.1659 | 0.0007003 | 0.004222 | 2019 | 334.9 | 0.02985 |

## Prefill / decode split

| gpu | model | precision | batch | j_per_output_token | prefill_j_per_request | prefill_share | decode_only_j_per_output_token |
|---|---|---|---|---|---|---|---|
| a6000 | granite-3.3-8b | bf16 | 1 | 7.642 | 51.16 | 0.006538 | 7.593 |
| a6000 | granite-3.3-8b | bf16 | 4 | 2.029 | 48.6 | 0.02339 | 1.982 |
| a6000 | granite-3.3-8b | bf16 | 16 | 0.6388 | 46.26 | 0.07072 | 0.5936 |
| a6000 | granite-3.3-8b | bf16 | 28 | 0.4413 | 46.15 | 0.1021 | 0.3962 |
| a6000 | granite-3.3-8b | bf16 | 64 | 0.2934 | 46.02 | 0.1532 | 0.2485 |
| a6000 | granite-3.3-8b | fp8 | 1 | 4.294 | 49.79 | 0.01132 | 4.246 |
| a6000 | granite-3.3-8b | fp8 | 4 | 1.212 | 47.24 | 0.03805 | 1.166 |
| a6000 | granite-3.3-8b | fp8 | 16 | 0.4301 | 45.96 | 0.1044 | 0.3852 |
| a6000 | granite-3.3-8b | fp8 | 28 | 0.3199 | 45.79 | 0.1398 | 0.2752 |
| a6000 | granite-3.3-8b | fp8 | 64 | 0.2383 | 45.85 | 0.1879 | 0.1936 |
| a6000 | granite-3.3-8b | int4 | 1 | 2.648 | 50.87 | 0.01876 | 2.598 |
| a6000 | granite-3.3-8b | int4 | 4 | 0.7534 | 49.24 | 0.06383 | 0.7053 |
| a6000 | granite-3.3-8b | int4 | 16 | 0.2736 | 48.2 | 0.172 | 0.2265 |
| a6000 | granite-3.3-8b | int4 | 28 | 0.214 | 47.97 | 0.2189 | 0.1672 |
| a6000 | granite-3.3-8b | int4 | 64 | 0.1724 | 47.96 | 0.2717 | 0.1256 |
| a6000 | llama-3-8b | bf16 | 1 | 6.952 | 44.22 | 0.006212 | 6.908 |
| a6000 | llama-3-8b | bf16 | 4 | 1.884 | 41.8 | 0.02166 | 1.844 |
| a6000 | llama-3-8b | bf16 | 16 | 0.5822 | 39.95 | 0.06701 | 0.5432 |
| a6000 | llama-3-8b | bf16 | 28 | 0.3867 | 39.99 | 0.101 | 0.3477 |
| a6000 | llama-3-8b | bf16 | 64 | 0.2509 | 39.98 | 0.1556 | 0.2118 |
| a6000 | llama-3-8b | fp8 | 1 | 3.989 | 43.74 | 0.01071 | 3.946 |
| a6000 | llama-3-8b | fp8 | 4 | 1.109 | 41.2 | 0.03626 | 1.069 |
| a6000 | llama-3-8b | fp8 | 16 | 0.3798 | 39.92 | 0.1026 | 0.3408 |
| a6000 | llama-3-8b | fp8 | 28 | 0.2787 | 39.81 | 0.1395 | 0.2398 |
| a6000 | llama-3-8b | fp8 | 64 | 0.2022 | 39.62 | 0.1913 | 0.1636 |
| l40 | granite-3.3-8b | bf16 | 1 | 6.474 | 56.97 | 0.008594 | 6.418 |
| l40 | granite-3.3-8b | bf16 | 4 | 1.683 | 55.66 | 0.0323 | 1.629 |
| l40 | granite-3.3-8b | bf16 | 16 | 0.5611 | 52.74 | 0.09179 | 0.5096 |
| l40 | granite-3.3-8b | bf16 | 28 | 0.4222 | 52.79 | 0.1221 | 0.3707 |
| l40 | granite-3.3-8b | bf16 | 64 | 0.2835 | 52.3 | 0.1802 | 0.2324 |
| l40 | granite-3.3-8b | fp8 | 1 | 3.583 | 27.58 | 0.007516 | 3.557 |
| l40 | granite-3.3-8b | fp8 | 4 | 1.015 | 27.4 | 0.02637 | 0.9882 |
| l40 | granite-3.3-8b | fp8 | 16 | 0.3563 | 27.76 | 0.07608 | 0.3292 |
| l40 | granite-3.3-8b | fp8 | 28 | 0.2729 | 27.74 | 0.09926 | 0.2458 |
| l40 | granite-3.3-8b | fp8 | 64 | 0.2056 | 27.83 | 0.1322 | 0.1784 |
| l40 | llama-3-8b | bf16 | 1 | 5.952 | 51.33 | 0.008422 | 5.902 |
| l40 | llama-3-8b | bf16 | 4 | 1.549 | 50.91 | 0.03209 | 1.499 |
| l40 | llama-3-8b | bf16 | 16 | 0.5089 | 47.45 | 0.09105 | 0.4626 |
| l40 | llama-3-8b | bf16 | 28 | 0.379 | 47.41 | 0.1222 | 0.3327 |
| l40 | llama-3-8b | bf16 | 64 | 0.2464 | 47.36 | 0.1877 | 0.2002 |
| l40 | llama-3-8b | fp8 | 1 | 3.474 | 25.32 | 0.007126 | 3.445 |
| l40 | llama-3-8b | fp8 | 4 | 0.978 | 25.45 | 0.02542 | 0.9531 |
| l40 | llama-3-8b | fp8 | 16 | 0.334 | 25.98 | 0.07597 | 0.3086 |
| l40 | llama-3-8b | fp8 | 28 | 0.2491 | 25.84 | 0.1013 | 0.2239 |
| l40 | llama-3-8b | fp8 | 64 | 0.1829 | 25.9 | 0.1383 | 0.1576 |
| l40s | granite-3.3-8b | bf16 | 1 | 6.322 | 33.79 | 0.005219 | 6.289 |
| l40s | granite-3.3-8b | bf16 | 4 | 1.634 | 31.93 | 0.01908 | 1.603 |
| l40s | granite-3.3-8b | bf16 | 16 | 0.5298 | 34.42 | 0.06345 | 0.4962 |
| l40s | granite-3.3-8b | bf16 | 28 | 0.3906 | 34.15 | 0.08538 | 0.3573 |
| l40s | granite-3.3-8b | bf16 | 64 | 0.2671 | 34.51 | 0.1262 | 0.2334 |
| l40s | granite-3.3-8b | fp8 | 1 | 3.52 | 23.14 | 0.006419 | 3.498 |
| l40s | granite-3.3-8b | fp8 | 4 | 1 | 23.02 | 0.02248 | 0.9779 |
| l40s | granite-3.3-8b | fp8 | 16 | 0.3443 | 22.99 | 0.06521 | 0.3219 |
| l40s | granite-3.3-8b | fp8 | 28 | 0.2621 | 23.29 | 0.08676 | 0.2394 |
| l40s | granite-3.3-8b | fp8 | 64 | 0.194 | 23.12 | 0.1164 | 0.1715 |
| l40s | granite-3.3-8b | int4 | 1 | 2.119 | 28.82 | 0.01328 | 2.091 |
| l40s | granite-3.3-8b | int4-kv16 | 1 | 2.023 | 30.26 | 0.01461 | 1.993 |
| l40s | granite-3.3-8b | int4-kv16 | 4 | 0.6157 | 29.69 | 0.0471 | 0.5867 |
| l40s | granite-3.3-8b | int4-kv16 | 16 | 0.2646 | 30.32 | 0.1119 | 0.235 |
| l40s | granite-3.3-8b | int4-kv16 | 28 | 0.2252 | 30.85 | 0.1338 | 0.195 |
| l40s | granite-3.3-8b | int4-kv16 | 64 | 0.1848 | 30.72 | 0.1623 | 0.1548 |
| l40s | llama-3-8b | bf16 | 1 | 6.192 | 29.16 | 0.004599 | 6.163 |
| l40s | llama-3-8b | bf16 | 4 | 1.581 | 27.6 | 0.01704 | 1.555 |
| l40s | llama-3-8b | bf16 | 16 | 0.507 | 28.74 | 0.05536 | 0.4789 |
| l40s | llama-3-8b | bf16 | 28 | 0.3664 | 28.3 | 0.07543 | 0.3387 |
| l40s | llama-3-8b | bf16 | 64 | 0.2354 | 28.26 | 0.1172 | 0.2078 |
| l40s | llama-3-8b | fp8 | 1 | 3.516 | 20.07 | 0.005574 | 3.496 |
| l40s | llama-3-8b | fp8 | 4 | 0.9736 | 19.34 | 0.0194 | 0.9547 |
| l40s | llama-3-8b | fp8 | 16 | 0.3273 | 19.49 | 0.05816 | 0.3082 |
| l40s | llama-3-8b | fp8 | 28 | 0.2435 | 19.58 | 0.07852 | 0.2244 |
| l40s | llama-3-8b | fp8 | 64 | 0.1753 | 19.5 | 0.1086 | 0.1563 |
| l40s | llama-3-8b | int4-kv16 | 1 | 2.18 | 26.26 | 0.01176 | 2.155 |
| l40s | llama-3-8b | int4-kv16 | 4 | 0.6318 | 25.81 | 0.03989 | 0.6066 |
| l40s | llama-3-8b | int4-kv16 | 16 | 0.2578 | 25.8 | 0.09774 | 0.2326 |
| l40s | llama-3-8b | int4-kv16 | 28 | 0.2113 | 25.7 | 0.1188 | 0.1862 |
| l40s | llama-3-8b | int4-kv16 | 64 | 0.1659 | 26.01 | 0.1531 | 0.1405 |

## Sensor characterisation (E0)

| gpu | name | idle_w | steady_w | steady_trace_vs_counter | steady_instant_vs_counter | update_power_usage_ms | update_power_instant_ms | update_energy_counter_ms | step_rise_90_ms | step_fall_10_ms | square_worst_trace_vs_counter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a6000 | NVIDIA RTX A6000 | 50.56 | 298.1 | 0.03166 | 0.01082 | 499.9 | 500 | 99.95 | 1005 |  | 0.04494 |
| l40 | NVIDIA L40 | 84.77 | 300 | 0.01738 | 0.002292 | 101.5 | 102.8 | 99.91 | 1085 | 2013 | 0.1046 |
| l40s | NVIDIA L40S | 81.55 | 348.5 | 0.01592 | 0.001459 | 100 | 99.99 | 100.1 | 1088 | 1986 | 0.1018 |

## Board fingerprints (per job)

| gpu | uuid | idle_w | busy_w | mj_per_matmul | mj_per_matmul_idle_sub | matmul_ms | busy_sm_clock_mhz | trace_vs_counter |
|---|---|---|---|---|---|---|---|---|
| a6000 | GPU-0d79d040-4919-325d-ced4-45d4b94a5595 | 61.28 | 298.9 | 361.2 | 287.2 | 1.128 | 1613 | 0.0009648 |
| a6000 | GPU-1f12d6da-ef21-aebc-7b9b-4aeaac467f83 | 83.29 | 298.9 | 373.8 | 269.7 | 1.166 | 1557 | 0.001126 |
| a6000 | GPU-1f12d6da-ef21-aebc-7b9b-4aeaac467f83 | 79.28 | 298.9 | 371.7 | 273.1 | 1.164 | 1568 | 0.001392 |
| a6000 | GPU-5abfc36d-da07-aa54-f5f1-0f633def7ae6 | 66.24 | 299 | 365.2 | 284.3 | 1.139 | 1592 | 0.0008059 |
| a6000 | GPU-74304abd-be3c-3a80-bc48-a442a8b4260d | 70.94 | 299 | 368.7 | 281.2 | 1.152 | 1583 | 0.000995 |
| a6000 | GPU-74304abd-be3c-3a80-bc48-a442a8b4260d | 73.81 | 299 | 369.5 | 278.2 | 1.147 | 1580 | 0.001099 |
| a6000 | GPU-dcc94143-a65c-ea0c-f3a2-8973af7bc09a | 59.51 | 298.9 | 363 | 290.7 | 1.133 | 1603 | 0.001289 |
| l40 | GPU-73cc5bc3-7555-7657-ff82-b075177806b0 | 77.74 | 299.8 | 376.4 | 278.7 | 0.8479 | 1607 | 0.0009205 |
| l40 | GPU-81636f80-526e-20d7-f73e-b25b1e199b31 | 81.24 | 299.9 | 390.8 | 284.9 | 0.9135 | 1548 | 0.001065 |
| l40 | GPU-81636f80-526e-20d7-f73e-b25b1e199b31 | 78.18 | 299.4 | 371.1 | 274.2 | 0.9073 | 1628 | 0.0008852 |
| l40s | GPU-18f2dc76-dcf4-86b9-1055-5c8aa56e7db0 | 78.72 | 348.8 | 210.3 | 162.8 | 0.4995 | 1850 | 0.000936 |
| l40s | GPU-4006cc34-bf7b-5205-5b8a-faeeb23c7b37 | 79.17 | 348.8 | 208.5 | 161.1 | 0.513 | 1854 | 0.0009173 |
| l40s | GPU-4006cc34-bf7b-5205-5b8a-faeeb23c7b37 | 81.47 | 348.9 | 211.6 | 162.2 | 0.5093 | 1835 | 0.001233 |
| l40s | GPU-6f1de0a3-3137-29b5-1375-48627a1179f8 | 84.69 | 343 | 205.1 | 154.5 | 0.5233 | 1865 | 0.001049 |
| l40s | GPU-6f1de0a3-3137-29b5-1375-48627a1179f8 | 80.46 | 343.5 | 202.4 | 155 | 0.5217 | 1901 | 0.003484 |
| l40s | GPU-7348c99e-a868-cd47-95d4-b514d5e95fff | 84.62 | 345.7 | 205.6 | 155.3 | 0.5182 | 1888 | 0.0009143 |
| l40s | GPU-7348c99e-a868-cd47-95d4-b514d5e95fff | 78.72 | 348.7 | 203.1 | 157.3 | 0.5324 | 1912 | 0.001089 |
| l40s | GPU-8c392705-6150-d6b1-643b-e4f05a5ec32d | 83.57 | 348.6 | 211.7 | 161 | 0.5173 | 1814 | 0.000991 |
| l40s | GPU-8c392705-6150-d6b1-643b-e4f05a5ec32d | 82.86 | 348.7 | 211.5 | 161.3 | 0.5141 | 1840 | 0.0003479 |
| l40s | GPU-8e80ff64-241d-ca5b-8d6e-524a59f0fa53 | 81.29 | 348.8 | 207.1 | 158.8 | 0.5282 | 1898 | 9.781e-05 |

## Accuracy

| ('model', '') | ('precision', '') | ('gpu', '') | ('arc_challenge', 'acc') | ('arc_challenge', 'acc_norm') | ('arc_challenge', 'sample_len') | ('gsm8k', 'exact_match') | ('gsm8k', 'sample_len') | ('hellaswag', 'acc') | ('hellaswag', 'acc_norm') | ('hellaswag', 'sample_len') | ('mmlu', 'acc') | ('mmlu', 'sample_len') | ('mmlu_abstract_algebra', 'acc') | ('mmlu_abstract_algebra', 'sample_len') | ('mmlu_anatomy', 'acc') | ('mmlu_anatomy', 'sample_len') | ('mmlu_astronomy', 'acc') | ('mmlu_astronomy', 'sample_len') | ('mmlu_business_ethics', 'acc') | ('mmlu_business_ethics', 'sample_len') | ('mmlu_clinical_knowledge', 'acc') | ('mmlu_clinical_knowledge', 'sample_len') | ('mmlu_college_biology', 'acc') | ('mmlu_college_biology', 'sample_len') | ('mmlu_college_chemistry', 'acc') | ('mmlu_college_chemistry', 'sample_len') | ('mmlu_college_computer_science', 'acc') | ('mmlu_college_computer_science', 'sample_len') | ('mmlu_college_mathematics', 'acc') | ('mmlu_college_mathematics', 'sample_len') | ('mmlu_college_medicine', 'acc') | ('mmlu_college_medicine', 'sample_len') | ('mmlu_college_physics', 'acc') | ('mmlu_college_physics', 'sample_len') | ('mmlu_computer_security', 'acc') | ('mmlu_computer_security', 'sample_len') | ('mmlu_conceptual_physics', 'acc') | ('mmlu_conceptual_physics', 'sample_len') | ('mmlu_econometrics', 'acc') | ('mmlu_econometrics', 'sample_len') | ('mmlu_electrical_engineering', 'acc') | ('mmlu_electrical_engineering', 'sample_len') | ('mmlu_elementary_mathematics', 'acc') | ('mmlu_elementary_mathematics', 'sample_len') | ('mmlu_formal_logic', 'acc') | ('mmlu_formal_logic', 'sample_len') | ('mmlu_global_facts', 'acc') | ('mmlu_global_facts', 'sample_len') | ('mmlu_high_school_biology', 'acc') | ('mmlu_high_school_biology', 'sample_len') | ('mmlu_high_school_chemistry', 'acc') | ('mmlu_high_school_chemistry', 'sample_len') | ('mmlu_high_school_computer_science', 'acc') | ('mmlu_high_school_computer_science', 'sample_len') | ('mmlu_high_school_european_history', 'acc') | ('mmlu_high_school_european_history', 'sample_len') | ('mmlu_high_school_geography', 'acc') | ('mmlu_high_school_geography', 'sample_len') | ('mmlu_high_school_government_and_politics', 'acc') | ('mmlu_high_school_government_and_politics', 'sample_len') | ('mmlu_high_school_macroeconomics', 'acc') | ('mmlu_high_school_macroeconomics', 'sample_len') | ('mmlu_high_school_mathematics', 'acc') | ('mmlu_high_school_mathematics', 'sample_len') | ('mmlu_high_school_microeconomics', 'acc') | ('mmlu_high_school_microeconomics', 'sample_len') | ('mmlu_high_school_physics', 'acc') | ('mmlu_high_school_physics', 'sample_len') | ('mmlu_high_school_psychology', 'acc') | ('mmlu_high_school_psychology', 'sample_len') | ('mmlu_high_school_statistics', 'acc') | ('mmlu_high_school_statistics', 'sample_len') | ('mmlu_high_school_us_history', 'acc') | ('mmlu_high_school_us_history', 'sample_len') | ('mmlu_high_school_world_history', 'acc') | ('mmlu_high_school_world_history', 'sample_len') | ('mmlu_human_aging', 'acc') | ('mmlu_human_aging', 'sample_len') | ('mmlu_human_sexuality', 'acc') | ('mmlu_human_sexuality', 'sample_len') | ('mmlu_humanities', 'acc') | ('mmlu_humanities', 'sample_len') | ('mmlu_international_law', 'acc') | ('mmlu_international_law', 'sample_len') | ('mmlu_jurisprudence', 'acc') | ('mmlu_jurisprudence', 'sample_len') | ('mmlu_logical_fallacies', 'acc') | ('mmlu_logical_fallacies', 'sample_len') | ('mmlu_machine_learning', 'acc') | ('mmlu_machine_learning', 'sample_len') | ('mmlu_management', 'acc') | ('mmlu_management', 'sample_len') | ('mmlu_marketing', 'acc') | ('mmlu_marketing', 'sample_len') | ('mmlu_medical_genetics', 'acc') | ('mmlu_medical_genetics', 'sample_len') | ('mmlu_miscellaneous', 'acc') | ('mmlu_miscellaneous', 'sample_len') | ('mmlu_moral_disputes', 'acc') | ('mmlu_moral_disputes', 'sample_len') | ('mmlu_moral_scenarios', 'acc') | ('mmlu_moral_scenarios', 'sample_len') | ('mmlu_nutrition', 'acc') | ('mmlu_nutrition', 'sample_len') | ('mmlu_other', 'acc') | ('mmlu_other', 'sample_len') | ('mmlu_philosophy', 'acc') | ('mmlu_philosophy', 'sample_len') | ('mmlu_prehistory', 'acc') | ('mmlu_prehistory', 'sample_len') | ('mmlu_professional_accounting', 'acc') | ('mmlu_professional_accounting', 'sample_len') | ('mmlu_professional_law', 'acc') | ('mmlu_professional_law', 'sample_len') | ('mmlu_professional_medicine', 'acc') | ('mmlu_professional_medicine', 'sample_len') | ('mmlu_professional_psychology', 'acc') | ('mmlu_professional_psychology', 'sample_len') | ('mmlu_public_relations', 'acc') | ('mmlu_public_relations', 'sample_len') | ('mmlu_security_studies', 'acc') | ('mmlu_security_studies', 'sample_len') | ('mmlu_social_sciences', 'acc') | ('mmlu_social_sciences', 'sample_len') | ('mmlu_sociology', 'acc') | ('mmlu_sociology', 'sample_len') | ('mmlu_stem', 'acc') | ('mmlu_stem', 'sample_len') | ('mmlu_us_foreign_policy', 'acc') | ('mmlu_us_foreign_policy', 'sample_len') | ('mmlu_virology', 'acc') | ('mmlu_virology', 'sample_len') | ('mmlu_world_religions', 'acc') | ('mmlu_world_religions', 'sample_len') |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| granite-3.3-8b | bf16 | l40 | 0.6382 | 0.6672 | 1172 | 0.6751 | 1319 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| granite-3.3-8b | fp8 | a6000 | 0.6288 | 0.663 | 1172 | 0.7062 | 1319 | 0.6684 | 0.8433 | 1.004e+04 | 0.6447 | 1.404e+04 | 0.35 | 100 | 0.5481 | 135 | 0.7763 | 152 | 0.62 | 100 | 0.7321 | 265 | 0.7639 | 144 | 0.5 | 100 | 0.58 | 100 | 0.36 | 100 | 0.6069 | 173 | 0.3824 | 102 | 0.8 | 100 | 0.5915 | 235 | 0.4474 | 114 | 0.6069 | 145 | 0.463 | 378 | 0.4683 | 126 | 0.46 | 100 | 0.7677 | 310 | 0.5665 | 203 | 0.71 | 100 | 0.8 | 165 | 0.7929 | 198 | 0.886 | 193 | 0.6128 | 390 | 0.3704 | 270 | 0.6891 | 238 | 0.3444 | 151 | 0.8477 | 545 | 0.5556 | 216 | 0.8235 | 204 | 0.8017 | 237 | 0.7175 | 223 | 0.7099 | 131 | 0.6166 | 4705 | 0.7934 | 121 | 0.7593 | 108 | 0.7607 | 163 | 0.4464 | 112 | 0.767 | 103 | 0.8504 | 234 | 0.68 | 100 | 0.8186 | 783 | 0.685 | 346 | 0.505 | 895 | 0.683 | 306 | 0.6907 | 3107 | 0.6849 | 311 | 0.7037 | 324 | 0.5 | 282 | 0.5085 | 1534 | 0.5846 | 272 | 0.6618 | 612 | 0.6545 | 110 | 0.7347 | 245 | 0.7338 | 3077 | 0.8557 | 201 | 0.5544 | 3153 | 0.92 | 100 | 0.5 | 166 | 0.8187 | 171 |
| granite-3.3-8b | fp8 | l40s | 0.6263 | 0.6647 | 1172 | 0.7096 | 1319 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| llama-3-8b | fp8 | a6000 | 0.552 | 0.5956 | 1172 | 0.4761 | 1319 | 0.62 | 0.8181 | 1.004e+04 | 0.6527 | 1.404e+04 | 0.32 | 100 | 0.6815 | 135 | 0.6908 | 152 | 0.65 | 100 | 0.7585 | 265 | 0.7639 | 144 | 0.48 | 100 | 0.55 | 100 | 0.35 | 100 | 0.6243 | 173 | 0.451 | 102 | 0.8 | 100 | 0.6 | 235 | 0.4825 | 114 | 0.669 | 145 | 0.4206 | 378 | 0.4683 | 126 | 0.36 | 100 | 0.7903 | 310 | 0.5468 | 203 | 0.67 | 100 | 0.7576 | 165 | 0.8131 | 198 | 0.8912 | 193 | 0.6462 | 390 | 0.4111 | 270 | 0.7311 | 238 | 0.4437 | 151 | 0.8422 | 545 | 0.5417 | 216 | 0.8431 | 204 | 0.8397 | 237 | 0.7265 | 223 | 0.7634 | 131 | 0.5938 | 4705 | 0.8595 | 121 | 0.7222 | 108 | 0.7362 | 163 | 0.5357 | 112 | 0.8932 | 103 | 0.9017 | 234 | 0.81 | 100 | 0.8225 | 783 | 0.7283 | 346 | 0.4022 | 895 | 0.7549 | 306 | 0.7271 | 3107 | 0.746 | 311 | 0.716 | 324 | 0.5 | 282 | 0.4694 | 1534 | 0.7059 | 272 | 0.7239 | 612 | 0.7091 | 110 | 0.7429 | 245 | 0.7585 | 3077 | 0.8507 | 201 | 0.5639 | 3153 | 0.87 | 100 | 0.5723 | 166 | 0.8246 | 171 |

## Figures

![energy_latency_tradeoff](figures/energy_latency_tradeoff.png)

![factor_summary](figures/factor_summary.png)

![j_per_token_vs_batch](figures/j_per_token_vs_batch.png)

![power_vs_batch](figures/power_vs_batch.png)

![throughput_vs_batch](figures/throughput_vs_batch.png)

![trace_vs_counter](figures/trace_vs_counter.png)
