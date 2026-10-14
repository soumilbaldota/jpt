# Joules per token — analysis report

Runs: 133 (133 valid) | metric: `j_per_output_token` | GPUs: ['a6000'] | vLLM: ['0.30.0+cu129'] | harness commits: ['4033d5c']

Validity: trace vs counter within 5%, all requests exact, window >= min duration. Excluded runs: 0. Decode runs with effective concurrency < 0.9 x batch: 0.


## Q1 — factor ratios (worst / best J/token, other factors fixed)

| factor | model | count | median | min | max |
|---|---|---|---|---|---|
| batch | granite-3.3-8b | 3 | 18.02 | 15.36 | 26.05 |
| batch | llama-3-8b | 2 | 23.71 | 19.7 | 27.71 |
| precision | granite-3.3-8b | 5 | 2.335 | 1.702 | 2.886 |
| precision | llama-3-8b | 5 | 1.533 | 1.24 | 1.745 |

Full table with per-cell propagated uncertainty: `factor_ratios.csv`.

## Q1 — GPU vs RTX A6000 (same model, precision, batch)

_(no data yet)_

## Q1 — Shapley split, baseline RTX A6000 · BF16 · batch 1 → target

`*_factor` = multiplicative J/token reduction attributed to that factor; their product equals `total_ratio`. Only targets whose 8 corner configurations were all measured appear.

_(no data yet)_

## Q1 — main-effects log-linear fit (R² = 0.995)

| term | multiplier_vs_reference |
|---|---|
| intercept | 6.907 |
| model_llama-3-8b | 0.892 |
| precision_fp8 | 0.6653 |
| precision_int4 | 0.4347 |
| batch_16 | 0.09287 |
| batch_28 | 0.06702 |
| batch_4 | 0.2761 |
| batch_64 | 0.04797 |

## E5 — INT4 with 8-bit vs 16-bit KV cache

_(no data yet)_

## Batch limits from KV-cache capacity

| gpu | model | precision | max_batch_fits | skipped_batches |
|---|---|---|---|---|
| a6000 | granite-3.3-8b | bf16 | 83 | [] |
| a6000 | granite-3.3-8b | fp8 | 107 | [] |
| a6000 | granite-3.3-8b | int4 | 236 | [] |
| a6000 | llama-3-8b | bf16 | 105 | [] |
| a6000 | llama-3-8b | fp8 | 130 | [] |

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
| a6000 | granite-3.3-8b | int4 | 4 | 2 | 0.753 | 0.000156 | 0.0002072 | 395.8 | 298 | 0.009579 |
| a6000 | granite-3.3-8b | int4 | 16 | 2 | 0.2736 | 0.0002555 | 0.0009339 | 1091 | 298.5 | 0.01285 |
| a6000 | granite-3.3-8b | int4 | 28 | 2 | 0.214 | 0.000131 | 0.0006119 | 1395 | 298.5 | 0.01755 |
| a6000 | granite-3.3-8b | int4 | 64 | 3 | 0.1724 | 0.0002645 | 0.001534 | 1729 | 298.1 | 0.03308 |
| a6000 | llama-3-8b | bf16 | 1 | 3 | 6.952 | 0.03867 | 0.005563 | 42.87 | 298 | 0.0232 |
| a6000 | llama-3-8b | bf16 | 4 | 3 | 1.884 | 0.0006254 | 0.0003319 | 158.6 | 298.9 | 0.02477 |
| a6000 | llama-3-8b | bf16 | 16 | 3 | 0.5822 | 0.0002818 | 0.0004841 | 513.4 | 298.9 | 0.02966 |
| a6000 | llama-3-8b | bf16 | 28 | 3 | 0.3867 | 0.0002847 | 0.0007362 | 772.9 | 298.9 | 0.03407 |
| a6000 | llama-3-8b | bf16 | 64 | 3 | 0.2509 | 0.0001208 | 0.0004814 | 1191 | 298.9 | 0.05017 |
| a6000 | llama-3-8b | fp8 | 1 | 2 | 3.984 | 0.02433 | 0.006106 | 74.76 | 297.9 | 0.01325 |
| a6000 | llama-3-8b | fp8 | 4 | 2 | 1.107 | 0.0007006 | 0.0006328 | 269.9 | 298.8 | 0.01438 |
| a6000 | llama-3-8b | fp8 | 16 | 2 | 0.3799 | 0.0004836 | 0.001273 | 786.7 | 298.9 | 0.01884 |
| a6000 | llama-3-8b | fp8 | 28 | 2 | 0.2786 | 0.0001813 | 0.0006507 | 1074 | 299.2 | 0.02393 |
| a6000 | llama-3-8b | fp8 | 64 | 3 | 0.2022 | 0.0001885 | 0.0009322 | 1478 | 299 | 0.03976 |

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
| a6000 | granite-3.3-8b | int4 | 4 | 0.753 | 49.24 | 0.06387 | 0.7049 |
| a6000 | granite-3.3-8b | int4 | 16 | 0.2736 | 48.2 | 0.172 | 0.2265 |
| a6000 | granite-3.3-8b | int4 | 28 | 0.214 | 47.97 | 0.2189 | 0.1672 |
| a6000 | granite-3.3-8b | int4 | 64 | 0.1724 | 47.96 | 0.2717 | 0.1256 |
| a6000 | llama-3-8b | bf16 | 1 | 6.952 | 44.22 | 0.006212 | 6.908 |
| a6000 | llama-3-8b | bf16 | 4 | 1.884 | 41.8 | 0.02166 | 1.844 |
| a6000 | llama-3-8b | bf16 | 16 | 0.5822 | 39.95 | 0.06701 | 0.5432 |
| a6000 | llama-3-8b | bf16 | 28 | 0.3867 | 39.99 | 0.101 | 0.3477 |
| a6000 | llama-3-8b | bf16 | 64 | 0.2509 | 39.98 | 0.1556 | 0.2118 |
| a6000 | llama-3-8b | fp8 | 1 | 3.984 | 43.72 | 0.01072 | 3.942 |
| a6000 | llama-3-8b | fp8 | 4 | 1.107 | 41.15 | 0.0363 | 1.067 |
| a6000 | llama-3-8b | fp8 | 16 | 0.3799 | 39.94 | 0.1027 | 0.3409 |
| a6000 | llama-3-8b | fp8 | 28 | 0.2786 | 39.75 | 0.1394 | 0.2398 |
| a6000 | llama-3-8b | fp8 | 64 | 0.2022 | 39.76 | 0.192 | 0.1634 |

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
| a6000 | GPU-dcc94143-a65c-ea0c-f3a2-8973af7bc09a | 59.51 | 298.9 | 363 | 290.7 | 1.133 | 1603 | 0.001289 |
| l40 | GPU-81636f80-526e-20d7-f73e-b25b1e199b31 | 81.24 | 299.9 | 390.8 | 284.9 | 0.9135 | 1548 | 0.001065 |
| l40s | GPU-6f1de0a3-3137-29b5-1375-48627a1179f8 | 84.69 | 343 | 205.1 | 154.5 | 0.5233 | 1865 | 0.001049 |
| l40s | GPU-6f1de0a3-3137-29b5-1375-48627a1179f8 | 80.46 | 343.5 | 202.4 | 155 | 0.5217 | 1901 | 0.003484 |
| l40s | GPU-7348c99e-a868-cd47-95d4-b514d5e95fff | 84.62 | 345.7 | 205.6 | 155.3 | 0.5182 | 1888 | 0.0009143 |
| l40s | GPU-8c392705-6150-d6b1-643b-e4f05a5ec32d | 83.57 | 348.6 | 211.7 | 161 | 0.5173 | 1814 | 0.000991 |
| l40s | GPU-8c392705-6150-d6b1-643b-e4f05a5ec32d | 82.86 | 348.7 | 211.5 | 161.3 | 0.5141 | 1840 | 0.0003479 |

## Accuracy

| ('model', '') | ('precision', '') | ('gpu', '') | ('arc_challenge', 'acc') | ('arc_challenge', 'acc_norm') | ('arc_challenge', 'sample_len') | ('gsm8k', 'exact_match') | ('gsm8k', 'sample_len') | ('hellaswag', 'acc') | ('hellaswag', 'acc_norm') | ('hellaswag', 'sample_len') | ('mmlu', 'acc') | ('mmlu', 'sample_len') | ('mmlu_abstract_algebra', 'acc') | ('mmlu_abstract_algebra', 'sample_len') | ('mmlu_anatomy', 'acc') | ('mmlu_anatomy', 'sample_len') | ('mmlu_astronomy', 'acc') | ('mmlu_astronomy', 'sample_len') | ('mmlu_business_ethics', 'acc') | ('mmlu_business_ethics', 'sample_len') | ('mmlu_clinical_knowledge', 'acc') | ('mmlu_clinical_knowledge', 'sample_len') | ('mmlu_college_biology', 'acc') | ('mmlu_college_biology', 'sample_len') | ('mmlu_college_chemistry', 'acc') | ('mmlu_college_chemistry', 'sample_len') | ('mmlu_college_computer_science', 'acc') | ('mmlu_college_computer_science', 'sample_len') | ('mmlu_college_mathematics', 'acc') | ('mmlu_college_mathematics', 'sample_len') | ('mmlu_college_medicine', 'acc') | ('mmlu_college_medicine', 'sample_len') | ('mmlu_college_physics', 'acc') | ('mmlu_college_physics', 'sample_len') | ('mmlu_computer_security', 'acc') | ('mmlu_computer_security', 'sample_len') | ('mmlu_conceptual_physics', 'acc') | ('mmlu_conceptual_physics', 'sample_len') | ('mmlu_econometrics', 'acc') | ('mmlu_econometrics', 'sample_len') | ('mmlu_electrical_engineering', 'acc') | ('mmlu_electrical_engineering', 'sample_len') | ('mmlu_elementary_mathematics', 'acc') | ('mmlu_elementary_mathematics', 'sample_len') | ('mmlu_formal_logic', 'acc') | ('mmlu_formal_logic', 'sample_len') | ('mmlu_global_facts', 'acc') | ('mmlu_global_facts', 'sample_len') | ('mmlu_high_school_biology', 'acc') | ('mmlu_high_school_biology', 'sample_len') | ('mmlu_high_school_chemistry', 'acc') | ('mmlu_high_school_chemistry', 'sample_len') | ('mmlu_high_school_computer_science', 'acc') | ('mmlu_high_school_computer_science', 'sample_len') | ('mmlu_high_school_european_history', 'acc') | ('mmlu_high_school_european_history', 'sample_len') | ('mmlu_high_school_geography', 'acc') | ('mmlu_high_school_geography', 'sample_len') | ('mmlu_high_school_government_and_politics', 'acc') | ('mmlu_high_school_government_and_politics', 'sample_len') | ('mmlu_high_school_macroeconomics', 'acc') | ('mmlu_high_school_macroeconomics', 'sample_len') | ('mmlu_high_school_mathematics', 'acc') | ('mmlu_high_school_mathematics', 'sample_len') | ('mmlu_high_school_microeconomics', 'acc') | ('mmlu_high_school_microeconomics', 'sample_len') | ('mmlu_high_school_physics', 'acc') | ('mmlu_high_school_physics', 'sample_len') | ('mmlu_high_school_psychology', 'acc') | ('mmlu_high_school_psychology', 'sample_len') | ('mmlu_high_school_statistics', 'acc') | ('mmlu_high_school_statistics', 'sample_len') | ('mmlu_high_school_us_history', 'acc') | ('mmlu_high_school_us_history', 'sample_len') | ('mmlu_high_school_world_history', 'acc') | ('mmlu_high_school_world_history', 'sample_len') | ('mmlu_human_aging', 'acc') | ('mmlu_human_aging', 'sample_len') | ('mmlu_human_sexuality', 'acc') | ('mmlu_human_sexuality', 'sample_len') | ('mmlu_humanities', 'acc') | ('mmlu_humanities', 'sample_len') | ('mmlu_international_law', 'acc') | ('mmlu_international_law', 'sample_len') | ('mmlu_jurisprudence', 'acc') | ('mmlu_jurisprudence', 'sample_len') | ('mmlu_logical_fallacies', 'acc') | ('mmlu_logical_fallacies', 'sample_len') | ('mmlu_machine_learning', 'acc') | ('mmlu_machine_learning', 'sample_len') | ('mmlu_management', 'acc') | ('mmlu_management', 'sample_len') | ('mmlu_marketing', 'acc') | ('mmlu_marketing', 'sample_len') | ('mmlu_medical_genetics', 'acc') | ('mmlu_medical_genetics', 'sample_len') | ('mmlu_miscellaneous', 'acc') | ('mmlu_miscellaneous', 'sample_len') | ('mmlu_moral_disputes', 'acc') | ('mmlu_moral_disputes', 'sample_len') | ('mmlu_moral_scenarios', 'acc') | ('mmlu_moral_scenarios', 'sample_len') | ('mmlu_nutrition', 'acc') | ('mmlu_nutrition', 'sample_len') | ('mmlu_other', 'acc') | ('mmlu_other', 'sample_len') | ('mmlu_philosophy', 'acc') | ('mmlu_philosophy', 'sample_len') | ('mmlu_prehistory', 'acc') | ('mmlu_prehistory', 'sample_len') | ('mmlu_professional_accounting', 'acc') | ('mmlu_professional_accounting', 'sample_len') | ('mmlu_professional_law', 'acc') | ('mmlu_professional_law', 'sample_len') | ('mmlu_professional_medicine', 'acc') | ('mmlu_professional_medicine', 'sample_len') | ('mmlu_professional_psychology', 'acc') | ('mmlu_professional_psychology', 'sample_len') | ('mmlu_public_relations', 'acc') | ('mmlu_public_relations', 'sample_len') | ('mmlu_security_studies', 'acc') | ('mmlu_security_studies', 'sample_len') | ('mmlu_social_sciences', 'acc') | ('mmlu_social_sciences', 'sample_len') | ('mmlu_sociology', 'acc') | ('mmlu_sociology', 'sample_len') | ('mmlu_stem', 'acc') | ('mmlu_stem', 'sample_len') | ('mmlu_us_foreign_policy', 'acc') | ('mmlu_us_foreign_policy', 'sample_len') | ('mmlu_virology', 'acc') | ('mmlu_virology', 'sample_len') | ('mmlu_world_religions', 'acc') | ('mmlu_world_religions', 'sample_len') |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| granite-3.3-8b | fp8 | a6000 | 0.6288 | 0.663 | 1172 | 0.7062 | 1319 | 0.6684 | 0.8433 | 1.004e+04 | 0.6447 | 1.404e+04 | 0.35 | 100 | 0.5481 | 135 | 0.7763 | 152 | 0.62 | 100 | 0.7321 | 265 | 0.7639 | 144 | 0.5 | 100 | 0.58 | 100 | 0.36 | 100 | 0.6069 | 173 | 0.3824 | 102 | 0.8 | 100 | 0.5915 | 235 | 0.4474 | 114 | 0.6069 | 145 | 0.463 | 378 | 0.4683 | 126 | 0.46 | 100 | 0.7677 | 310 | 0.5665 | 203 | 0.71 | 100 | 0.8 | 165 | 0.7929 | 198 | 0.886 | 193 | 0.6128 | 390 | 0.3704 | 270 | 0.6891 | 238 | 0.3444 | 151 | 0.8477 | 545 | 0.5556 | 216 | 0.8235 | 204 | 0.8017 | 237 | 0.7175 | 223 | 0.7099 | 131 | 0.6166 | 4705 | 0.7934 | 121 | 0.7593 | 108 | 0.7607 | 163 | 0.4464 | 112 | 0.767 | 103 | 0.8504 | 234 | 0.68 | 100 | 0.8186 | 783 | 0.685 | 346 | 0.505 | 895 | 0.683 | 306 | 0.6907 | 3107 | 0.6849 | 311 | 0.7037 | 324 | 0.5 | 282 | 0.5085 | 1534 | 0.5846 | 272 | 0.6618 | 612 | 0.6545 | 110 | 0.7347 | 245 | 0.7338 | 3077 | 0.8557 | 201 | 0.5544 | 3153 | 0.92 | 100 | 0.5 | 166 | 0.8187 | 171 |
| llama-3-8b | fp8 | a6000 | 0.552 | 0.5956 | 1172 | 0.4761 | 1319 | 0.62 | 0.8181 | 1.004e+04 | 0.6527 | 1.404e+04 | 0.32 | 100 | 0.6815 | 135 | 0.6908 | 152 | 0.65 | 100 | 0.7585 | 265 | 0.7639 | 144 | 0.48 | 100 | 0.55 | 100 | 0.35 | 100 | 0.6243 | 173 | 0.451 | 102 | 0.8 | 100 | 0.6 | 235 | 0.4825 | 114 | 0.669 | 145 | 0.4206 | 378 | 0.4683 | 126 | 0.36 | 100 | 0.7903 | 310 | 0.5468 | 203 | 0.67 | 100 | 0.7576 | 165 | 0.8131 | 198 | 0.8912 | 193 | 0.6462 | 390 | 0.4111 | 270 | 0.7311 | 238 | 0.4437 | 151 | 0.8422 | 545 | 0.5417 | 216 | 0.8431 | 204 | 0.8397 | 237 | 0.7265 | 223 | 0.7634 | 131 | 0.5938 | 4705 | 0.8595 | 121 | 0.7222 | 108 | 0.7362 | 163 | 0.5357 | 112 | 0.8932 | 103 | 0.9017 | 234 | 0.81 | 100 | 0.8225 | 783 | 0.7283 | 346 | 0.4022 | 895 | 0.7549 | 306 | 0.7271 | 3107 | 0.746 | 311 | 0.716 | 324 | 0.5 | 282 | 0.4694 | 1534 | 0.7059 | 272 | 0.7239 | 612 | 0.7091 | 110 | 0.7429 | 245 | 0.7585 | 3077 | 0.8507 | 201 | 0.5639 | 3153 | 0.87 | 100 | 0.5723 | 166 | 0.8246 | 171 |

## Figures

![energy_latency_tradeoff](figures/energy_latency_tradeoff.png)

![factor_summary](figures/factor_summary.png)

![j_per_token_vs_batch](figures/j_per_token_vs_batch.png)

![power_vs_batch](figures/power_vs_batch.png)

![throughput_vs_batch](figures/throughput_vs_batch.png)

![trace_vs_counter](figures/trace_vs_counter.png)
