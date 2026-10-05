# Published figures (Q2)

One row per number taken from a paper. **Enter by hand from the paper; a second
team member verifies** (proposal §10 — no AI-generated figures).

| column | meaning |
|---|---|
| `system` | NorthPole, WaferLLM, SHIP, TPU v4, A100 baseline, ... |
| `ref` | proposal reference number, e.g. `[10]` |
| `model`, `params_b` | model as used in the paper |
| `weight_bits`, `kv_bits`, `batch`, `input_len`, `output_len` | as reported; leave blank if not stated |
| `phase` | `decode`, `prefill`, `end-to-end`, `training` (training rows are context only) |
| `boundary` | `chip`, `card`, `server`, `rack`, `facility` — what the power covers |
| `reported_value`, `reported_unit` | exactly as printed: `J/token`, `tokens/J`, `mJ/token`, `Wh/query`, `W` ... |
| `reported_power_w`, `reported_tok_per_s` | when the paper gives power and throughput instead of energy |
| `tokens_per_query` | needed only for `Wh/query` style numbers |
| `j_per_token` | leave blank: filled by `python -m jpt.published normalize` |
| `normalization_note` | written by the script; add your own caveats |
| `source_location` | "Table 3", "Fig. 7, p. 9" |
| `status` | `entered` → `verified` (only verified rows go into the final table) |

Commands:

    python -m jpt.published normalize    # compute j_per_token where possible (writes the CSV back)
    python -m jpt.published compare      # results/analysis/published_comparison.{csv,md}

`compare` places each published row next to our closest run and **lists** the
setup differences (precision, batch, boundary, model, sequence length); it does
not correct for them.
