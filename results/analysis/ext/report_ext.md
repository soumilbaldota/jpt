# Extensions E7-E11 — analysis report

Extension runs: 0 (0 valid; invalid runs are listed below)

_(no data yet)_

## E7 — context length (J per output token; prefill J per prompt token)

_(no data yet)_

## E7/E8 anchor: 1K/1K cells vs E3 (only max_model_len differs)

_(no data yet)_

## E8 — output length

_(no data yet)_

## E9 — open-loop arrivals

_(no data yet)_

## Latency targets (p90 TPOT)

| mode | gpu | model | precision | tpot_p90_target_ms | best_j | at | vs_unconstrained |
|---|---|---|---|---|---|---|---|
| closed | a6000 | granite-3.3-8b | bf16 | 25 |  | none meets it |  |
| closed | a6000 | granite-3.3-8b | bf16 | 50 | 0.4413 | batch 28 | 1.504 |
| closed | a6000 | granite-3.3-8b | bf16 | 100 | 0.2934 | batch 64 | 1 |
| closed | a6000 | granite-3.3-8b | fp8 | 25 | 0.4301 | batch 16 | 1.805 |
| closed | a6000 | granite-3.3-8b | fp8 | 50 | 0.2383 | batch 64 | 1 |
| closed | a6000 | granite-3.3-8b | fp8 | 100 | 0.2383 | batch 64 | 1 |
| closed | a6000 | granite-3.3-8b | int4 | 25 | 0.2157 | batch 28 | 1.251 |
| closed | a6000 | granite-3.3-8b | int4 | 50 | 0.1724 | batch 64 | 1 |
| closed | a6000 | granite-3.3-8b | int4 | 100 | 0.1724 | batch 64 | 1 |
| closed | a6000 | llama-3-8b | bf16 | 25 | 6.952 | batch 1 | 27.71 |
| closed | a6000 | llama-3-8b | bf16 | 50 | 0.3867 | batch 28 | 1.542 |
| closed | a6000 | llama-3-8b | bf16 | 100 | 0.2509 | batch 64 | 1 |
| closed | a6000 | llama-3-8b | fp8 | 25 | 0.3798 | batch 16 | 1.878 |
| closed | a6000 | llama-3-8b | fp8 | 50 | 0.2022 | batch 64 | 1 |
| closed | a6000 | llama-3-8b | fp8 | 100 | 0.2022 | batch 64 | 1 |
| closed | a6000 | llama-3-8b | int4 | 25 | 0.1958 | batch 28 | 1.272 |
| closed | a6000 | llama-3-8b | int4 | 50 | 0.1539 | batch 64 | 1 |
| closed | a6000 | llama-3-8b | int4 | 100 | 0.1539 | batch 64 | 1 |
| closed | l40 | granite-3.3-8b | bf16 | 25 | 6.474 | batch 1 | 22.84 |
| closed | l40 | granite-3.3-8b | bf16 | 50 | 0.4222 | batch 28 | 1.489 |
| closed | l40 | granite-3.3-8b | bf16 | 100 | 0.2835 | batch 64 | 1 |
| closed | l40 | granite-3.3-8b | fp8 | 25 | 0.3563 | batch 16 | 1.733 |
| closed | l40 | granite-3.3-8b | fp8 | 50 | 0.2056 | batch 64 | 1 |
| closed | l40 | granite-3.3-8b | fp8 | 100 | 0.2056 | batch 64 | 1 |
| closed | l40 | granite-3.3-8b | int4 | 25 | 0.1897 | batch 28 | 1.297 |
| closed | l40 | granite-3.3-8b | int4 | 50 | 0.1462 | batch 64 | 1 |
| closed | l40 | granite-3.3-8b | int4 | 100 | 0.1462 | batch 64 | 1 |
| closed | l40 | llama-3-8b | bf16 | 25 | 1.549 | batch 4 | 6.287 |
| closed | l40 | llama-3-8b | bf16 | 50 | 0.379 | batch 28 | 1.538 |
| closed | l40 | llama-3-8b | bf16 | 100 | 0.2464 | batch 64 | 1 |
| closed | l40 | llama-3-8b | fp8 | 25 | 0.2491 | batch 28 | 1.362 |
| closed | l40 | llama-3-8b | fp8 | 50 | 0.1829 | batch 64 | 1 |
| closed | l40 | llama-3-8b | fp8 | 100 | 0.1829 | batch 64 | 1 |
| closed | l40 | llama-3-8b | int4 | 25 | 0.1721 | batch 28 | 1.334 |
| closed | l40 | llama-3-8b | int4 | 50 | 0.129 | batch 64 | 1 |
| closed | l40 | llama-3-8b | int4 | 100 | 0.129 | batch 64 | 1 |
| closed | l40s | granite-3.3-8b | bf16 | 25 | 6.322 | batch 1 | 23.67 |
| closed | l40s | granite-3.3-8b | bf16 | 50 | 0.3906 | batch 28 | 1.462 |
| closed | l40s | granite-3.3-8b | bf16 | 100 | 0.2671 | batch 64 | 1 |
| closed | l40s | granite-3.3-8b | fp8 | 25 | 0.3443 | batch 16 | 1.775 |
| closed | l40s | granite-3.3-8b | fp8 | 50 | 0.194 | batch 64 | 1 |
| closed | l40s | granite-3.3-8b | fp8 | 100 | 0.194 | batch 64 | 1 |
| closed | l40s | granite-3.3-8b | int4 | 25 | 0.1917 | batch 28 | 1.334 |
| closed | l40s | granite-3.3-8b | int4 | 50 | 0.1437 | batch 64 | 1 |
| closed | l40s | granite-3.3-8b | int4 | 100 | 0.1437 | batch 64 | 1 |
| closed | l40s | llama-3-8b | bf16 | 25 | 1.581 | batch 4 | 6.719 |
| closed | l40s | llama-3-8b | bf16 | 50 | 0.2354 | batch 64 | 1 |
| closed | l40s | llama-3-8b | bf16 | 100 | 0.2354 | batch 64 | 1 |
| closed | l40s | llama-3-8b | fp8 | 25 | 0.2435 | batch 28 | 1.388 |
| closed | l40s | llama-3-8b | fp8 | 50 | 0.1753 | batch 64 | 1 |
| closed | l40s | llama-3-8b | fp8 | 100 | 0.1753 | batch 64 | 1 |
| closed | l40s | llama-3-8b | int4 | 25 | 0.1252 | batch 64 | 1 |
| closed | l40s | llama-3-8b | int4 | 50 | 0.1252 | batch 64 | 1 |
| closed | l40s | llama-3-8b | int4 | 100 | 0.1252 | batch 64 | 1 |

## E10 — tensor parallelism (2 GPUs)

_(no data yet)_

## E11 — MoE vs dense

_(no data yet)_

## TDP audit (rated TDP vs measured board power)

| exp | gpu | phase | precision | batch | load | tdp_w | mean_power_w | power_over_tdp | tdp_over_power | n_runs |
|---|---|---|---|---|---|---|---|---|---|---|
| grid | a6000 | decode | bf16 | 1 |  | 300 | 298.5 | 0.9949 | 1.005 | 6 |
| grid | a6000 | decode | bf16 | 4 |  | 300 | 298.9 | 0.9962 | 1.004 | 6 |
| grid | a6000 | decode | bf16 | 16 |  | 300 | 298.9 | 0.9964 | 1.004 | 6 |
| grid | a6000 | decode | bf16 | 28 |  | 300 | 298.9 | 0.9965 | 1.004 | 6 |
| grid | a6000 | decode | bf16 | 64 |  | 300 | 298.9 | 0.9963 | 1.004 | 6 |
| grid | a6000 | decode | fp8 | 1 |  | 300 | 298.1 | 0.9936 | 1.006 | 6 |
| grid | a6000 | decode | fp8 | 4 |  | 300 | 298.1 | 0.9935 | 1.007 | 6 |
| grid | a6000 | decode | fp8 | 16 |  | 300 | 298.8 | 0.9961 | 1.004 | 6 |
| grid | a6000 | decode | fp8 | 28 |  | 300 | 299.1 | 0.997 | 1.003 | 6 |
| grid | a6000 | decode | fp8 | 64 |  | 300 | 299.1 | 0.997 | 1.003 | 6 |
| grid | a6000 | decode | int4 | 1 |  | 300 | 297.7 | 0.9924 | 1.008 | 6 |
| grid | a6000 | decode | int4 | 4 |  | 300 | 298.4 | 0.9946 | 1.005 | 6 |
| grid | a6000 | decode | int4 | 16 |  | 300 | 298.6 | 0.9952 | 1.005 | 6 |
| grid | a6000 | decode | int4 | 28 |  | 300 | 298.8 | 0.9961 | 1.004 | 6 |
| grid | a6000 | decode | int4 | 64 |  | 300 | 298.4 | 0.9945 | 1.005 | 6 |
| grid | a6000 | decode | int4-kv16 | 1 |  | 300 | 298.3 | 0.9944 | 1.006 | 6 |
| grid | a6000 | decode | int4-kv16 | 4 |  | 300 | 298.4 | 0.9947 | 1.005 | 6 |
| grid | a6000 | decode | int4-kv16 | 16 |  | 300 | 298.7 | 0.9957 | 1.004 | 6 |
| grid | a6000 | decode | int4-kv16 | 28 |  | 300 | 298.8 | 0.9961 | 1.004 | 6 |
| grid | a6000 | decode | int4-kv16 | 64 |  | 300 | 298.5 | 0.9949 | 1.005 | 6 |
| grid | l40 | decode | bf16 | 1 |  | 300 | 275.1 | 0.9169 | 1.091 | 6 |
| grid | l40 | decode | bf16 | 4 |  | 300 | 258.6 | 0.8619 | 1.16 | 6 |
| grid | l40 | decode | bf16 | 16 |  | 300 | 279.5 | 0.9316 | 1.073 | 6 |
| grid | l40 | decode | bf16 | 28 |  | 300 | 290.6 | 0.9686 | 1.032 | 6 |
| grid | l40 | decode | bf16 | 64 |  | 300 | 298.3 | 0.9942 | 1.006 | 6 |
| grid | l40 | decode | fp8 | 1 |  | 300 | 233.2 | 0.7773 | 1.287 | 6 |
| grid | l40 | decode | fp8 | 4 |  | 300 | 238.5 | 0.795 | 1.258 | 6 |
| grid | l40 | decode | fp8 | 16 |  | 300 | 254.8 | 0.8493 | 1.178 | 6 |
| grid | l40 | decode | fp8 | 28 |  | 300 | 268.7 | 0.8957 | 1.116 | 6 |
| grid | l40 | decode | fp8 | 64 |  | 300 | 291.9 | 0.9731 | 1.028 | 6 |
| grid | l40 | decode | int4 | 1 |  | 300 | 256.3 | 0.8544 | 1.17 | 6 |
| grid | l40 | decode | int4 | 4 |  | 300 | 263.3 | 0.8775 | 1.14 | 6 |
| grid | l40 | decode | int4 | 16 |  | 300 | 292.5 | 0.975 | 1.026 | 6 |
| grid | l40 | decode | int4 | 28 |  | 300 | 299.6 | 0.9987 | 1.001 | 6 |
| grid | l40 | decode | int4 | 64 |  | 300 | 299.6 | 0.9986 | 1.001 | 6 |
| grid | l40 | decode | int4-kv16 | 1 |  | 300 | 265.5 | 0.8852 | 1.13 | 6 |
| grid | l40 | decode | int4-kv16 | 4 |  | 300 | 271.6 | 0.9054 | 1.105 | 6 |
| grid | l40 | decode | int4-kv16 | 16 |  | 300 | 293.8 | 0.9795 | 1.021 | 6 |
| grid | l40 | decode | int4-kv16 | 28 |  | 300 | 299.7 | 0.9991 | 1.001 | 6 |
| grid | l40 | decode | int4-kv16 | 64 |  | 300 | 299.6 | 0.9987 | 1.001 | 6 |
| grid | l40s | decode | bf16 | 1 |  | 350 | 278.7 | 0.7962 | 1.256 | 6 |
| grid | l40s | decode | bf16 | 4 |  | 350 | 262 | 0.7485 | 1.336 | 6 |
| grid | l40s | decode | bf16 | 16 |  | 350 | 283.4 | 0.8096 | 1.235 | 6 |
| grid | l40s | decode | bf16 | 28 |  | 350 | 299.9 | 0.8569 | 1.167 | 6 |
| grid | l40s | decode | bf16 | 64 |  | 350 | 316.5 | 0.9043 | 1.106 | 6 |
| grid | l40s | decode | fp8 | 1 |  | 350 | 233.8 | 0.6681 | 1.497 | 6 |
| grid | l40s | decode | fp8 | 4 |  | 350 | 240.4 | 0.6869 | 1.456 | 6 |
| grid | l40s | decode | fp8 | 16 |  | 350 | 255.4 | 0.7296 | 1.371 | 6 |
| grid | l40s | decode | fp8 | 28 |  | 350 | 270.2 | 0.7719 | 1.295 | 6 |
| grid | l40s | decode | fp8 | 64 |  | 350 | 294.7 | 0.842 | 1.188 | 6 |
| grid | l40s | decode | int4 | 1 |  | 350 | 251.3 | 0.7179 | 1.393 | 6 |
| grid | l40s | decode | int4 | 4 |  | 350 | 258.6 | 0.739 | 1.353 | 6 |
| grid | l40s | decode | int4 | 16 |  | 350 | 292.7 | 0.8362 | 1.196 | 6 |
| grid | l40s | decode | int4 | 28 |  | 350 | 316.1 | 0.9031 | 1.107 | 6 |
| grid | l40s | decode | int4 | 64 |  | 350 | 331.3 | 0.9465 | 1.057 | 6 |
| grid | l40s | decode | int4-kv16 | 1 |  | 350 | 270.8 | 0.7736 | 1.293 | 6 |
| grid | l40s | decode | int4-kv16 | 4 |  | 350 | 273.6 | 0.7817 | 1.279 | 6 |
| grid | l40s | decode | int4-kv16 | 16 |  | 350 | 302.3 | 0.8637 | 1.158 | 6 |
| grid | l40s | decode | int4-kv16 | 28 |  | 350 | 320.4 | 0.9153 | 1.093 | 6 |
| grid | l40s | decode | int4-kv16 | 64 |  | 350 | 326 | 0.9315 | 1.074 | 6 |

## Q2: workload-matched cells

| published_id | system | published_j_per_token | our_cell | our_j_per_output_token | our_decode_only_j_per_token | ratio_ours_over_published | published_rescaled_to_measured_power | remaining_differences |
|---|---|---|---|---|---|---|---|---|
| np9_l40s_b1 | NVIDIA L40S (1 card, vLLM 0.5.4, GPTQ Marlin) | 1.452 | l40s int4-kv16 b1: measured power / TDP = 0.77 |  |  |  | 1.123 | their throughput (3B model, vLLM 0.5.4); only the power is replaced |
| np9_l40s_b64 | NVIDIA L40S (1 card, vLLM 0.5.4, GPTQ Marlin) | 0.1166 | l40s int4-kv16 b64: measured power / TDP = 0.93 |  |  |  | 0.1086 | their throughput (3B model, vLLM 0.5.4); only the power is replaced |

## Figures

![slo_frontier](figures/slo_frontier.png)
