# Learnable linear plus nonlinear queries

For the 20k/60k-step configurations with exactly 2k warmup and the full
OpenWebText corpus, see [the longer-run protocol](LONG_RUNS.md).
To normalize the learned query projection in both linear-only and combined
queries, see [normalized query options](NORMALIZED_QUERIES.md).

`model.py` is the model cell from `notebooks/beyondlinearity_V3 (1).ipynb`
at upstream commit `b403f4cdd7b6cfc9cc0e50bbcd1bc3a23a97bb37`, with the new
`linear_plus_nonlinear` option. The existing notebook is preserved.

The new mode retains `c_attn = Linear(d, 3*d)` and adds the existing
RMSNorm → Linear(d, d/2) → GELU → Linear(d/2, d) → LayerNorm branch to
the learned query. Its effective query is `(X W_Q + f(X)) / 2`.
As in the existing nonlinear configuration, the division by two is applied
through `config.scale = 1 / (2 * sqrt(head_size))`; do not also divide `q`.
The runner sets this scale explicitly. The manual attention fallback now
uses `config.scale` too, matching the existing SDPA path.

## Pilot

```bash
python training/prepare_pilot_data.py
python training/test_query_modes.py
python training/run_pilot_queue.py
```

The queue runs seed 42 for all three modes (`original`, `residual_gelu`,
`linear_plus_nonlinear`) at 6 layers / width 512 / 8 heads and
12 layers / width 768 / 12 heads. Each run has 1,526 optimizer steps,
65,536 tokens per step, and 100,007,936 training tokens. Context length is
1,024; microbatch is 8 with 8 accumulation steps. Training uses BF16
autocast, fused AdamW, weight decay 0.1, gradient clipping at 1.0, and
100 warmup steps followed by cosine decay from 6e-4 to 6e-5. Dropout is zero.
Compilation is optional and disabled for this pilot.

OpenWebText is downloaded from a pinned revision of its converted Parquet
files, with shard order determined by seed 42. The subset contains 110M
training and 2M validation GPT-2 tokens, with an end-of-text token after
each document. Document hashes determine the split and remove exact
duplicates among processed shards. The manifest records revision, source
shards, counts, and binary SHA256 hashes. This is a new pilot split, not
the unavailable split from the original training runs.

Common tensors, corresponding K/V projections, and the shared nonlinear
branch start identically across modes. Initialization uses independent
random generators keyed by parameter name. All modes see the same shuffled
training blocks. Evaluation uses the same 128 validation blocks (131,072
tokens) at step 0, every 100 steps, and the final step.

Every run writes `config.json`, `metrics.jsonl`, `query_norms.csv`, and an
atomic `latest.pt` checkpoint containing optimizer and RNG states. The
configuration records total and non-embedding parameter counts, source
hashes, GPU, PyTorch/CUDA versions, and the data manifest. Use `--resume`
with the same arguments after interruption. SIGINT/SIGTERM requests a
checkpoint after the current optimizer step.

Final evaluation sweeps nonlinear multipliers 0, 0.25, 0.5, 0.75, and 1
while preserving attention scaling. `result.json` records these losses.
The queue stops on a failed job and regenerates `summary.csv`, validation
curves, and per-layer norm-ratio plots after each successful run.

```bash
python training/run_query_pilot.py --size base --mode linear_plus_nonlinear \
  --output runs/custom --tokens 100000000
python training/summarize_query_pilot.py runs/pilot_seed42
```

## Interpreting the diagnostics

`query_norms.csv` records the RMS of `X W_Q` (or `X` for `residual_gelu`),
the RMS of the nonlinear branch output, their ratio and cosine, the
Frobenius norm of `W_Q`, and individual nonlinear weight norms. RMS values
are aggregated over all sampled token coordinates before taking the square
root. In identity-query modes, the `W_Q` norm is empty, since there is no
learned query matrix. The nonlinear branch ends in LayerNorm, so its output
norm alone does not quantify useful nonlinear information.

These runs match architecture dimensions and training tokens, not parameter
count or FLOPs. The new mode adds approximately `layers * width**2`
parameters. An ablation loss increase establishes sensitivity to that
branch in the trained model; it is not proof that nonlinear functions are
necessary. Removing a branch also changes the attention-logit distribution.
This one-seed, 100M-token pilot is intended to guide longer, multi-seed runs.

## Environment used

Python 3.10, PyTorch 2.7.0, NumPy 1.26.4, tiktoken 0.14.0, PyArrow 25.0.1,
huggingface-hub 2.6.0, Matplotlib 3.5.1. PyTorch comes from the GPU host;
the remaining packages are installed in a dedicated virtual environment.
