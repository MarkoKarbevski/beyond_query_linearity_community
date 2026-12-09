# Normalizing the learned query projection

Set `linear_query_norm="layernorm"` in `GPTConfig`, or pass
`--linear-query-norm layernorm` to the training runner.

| Query mode | Effective query |
|---|---|
| `original`, norm `none` | `X W_Q` |
| `original`, norm `layernorm` | `LN(X W_Q)` |
| `linear_plus_nonlinear`, norm `none` | `(X W_Q + f(X)) / 2` |
| `linear_plus_nonlinear`, norm `layernorm` | `(LN(X W_Q) + f(X)) / 2` |

The new LayerNorm uses the same implementation as the nonlinear branch's
output norm: epsilon 1e-5, learned per-feature gain, and bias controlled by
the model's existing `bias` setting. The experimental configs use no bias.
It normalizes each token over all d query features before splitting into
attention heads. It operates on the projected activations, not the W_Q
weight matrix. W_Q remains trainable, and K/V projections are unchanged.

The mixed query's factor 1/2 is still applied exactly once through the
attention scale. The normalized linear-only baseline uses the standard
1/sqrt(head_size) scale. New normalization is optional and defaults to `none`.
Modes without the supported learned linear query branch reject this option.

## Diagnostics

- `raw_linear_rms`: RMS of `X W_Q` before the new normalization.
- `linear_rms`: RMS of the actual linear contribution, after normalization
  when enabled.
- `nonlinear_linear_rms_ratio`: RMS of `f(X)` divided by `linear_rms`.
- `wq_frobenius`: W_Q parameter norm, measured without normalization.
- `query_layernorm_output_weight_frobenius`: norm of the new learned gain.

With both contributions normalized, the output RMS ratio depends strongly
on the learned norm gains. Keep the raw projection norms and ablation
losses alongside that ratio when interpreting branch usage.

The norm adds d parameters per layer with bias disabled: 3,072 parameters
for the small model and 9,216 for the base model. Shared parameters retain
the same initialization across normalized and unnormalized comparisons.
Checkpoint metadata records the normalization choice; a checkpoint cannot
be resumed with a different normalization setting.

## Configurations

`configs/linear_query_normalized_20k.json` contains four runs: linear-only
and linear-plus-nonlinear queries, both normalized, at both model sizes.
They use the existing 20k steps, 2k warmup, 480-sequence effective batch,
seed 42, full OpenWebText corpus, and 9,830,400,000 tokens per model.
The original six-run configuration is unchanged.

```bash
python training/test_query_modes.py
python training/test_normalized_queries.py
python training/run_long_queue.py \
  --config training/configs/linear_query_normalized_20k.json \
  --output runs/normalized20k_seed42 --data /path/to/owt_full \
  --prepare-data --resume
```

To place this experiment after a running queue on the same GPU, add
`--wait-for-queue /path/to/previous/queue_status.json`. It starts only after
that queue reports completion, and stops if the previous queue reports a
failure. Use a separate checkout and output directory so active runs keep
their original model and diagnostic code.
