# Learnable scale on the identity query branch

Enable `--learnable-identity-scale` with `--mode residual_gelu` to use
`(s * X + f(X)) / 2`, where `*` is elementwise multiplication and `f` includes
the existing nonlinear output LayerNorm. Each attention layer has its own
trainable vector `s` of embedding width, initialized to ones. The identity
branch receives no new normalization, bias, or dense query projection.
The nonlinear output norm retains its independent learned scale.

The default attention scale still implements the fixed division by two;
the new option does not divide the query a second time. An explicit
`--attention-scale` remains an override, as in the existing D2Z experiments.

The vector is a registered [PyTorch Parameter](https://docs.pytorch.org/docs/2.7/generated/torch.nn.parameter.Parameter.html).
The existing AdamW grouping trains it without weight decay, just like the
normalization scale vectors. This adds 3,072 parameters for small and 9,216
for base. Shared parameters retain their matched initialization.

`query_norms.csv` reports `raw_linear_rms` for `X`, `linear_rms` for `s * X`,
and the nonlinear/linear ratio against the scaled identity branch. It also
records the scale vector's L2 norm, mean, minimum and maximum per layer.
Checkpoints retain the full learned vectors and their optimizer states.
Removing the nonlinear branch in the evaluation ablation keeps `s * X`.

The option is off by default. Existing modes, configurations and run names
remain unchanged. Resuming between fixed and learned identity variants is
rejected. Otherwise-identical older checkpoint metadata without the new
field is interpreted as fixed identity scaling.

`training/configs/identity_scaled_query_20k.json` prepares small and base
runs with the existing seed 42, 20k steps, 2k warmup, 480-sequence effective
batch and cosine schedule. Its job names end in `_identity_scaled`.
It has not been added to either live queue. Review the commands without
starting training:

```bash
python training/run_long_queue.py \
  --config training/configs/identity_scaled_query_20k.json \
  --output runs/identity_scaled20k_seed42 \
  --data data/owt_full --dry-run
```
