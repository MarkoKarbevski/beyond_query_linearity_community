# Learnable linear plus nonlinear query pilot

Completed 9 December 2026 at 15:38 Malaysia time on one NVIDIA A100 40 GB.
Six runs completed in approximately 67 minutes of wall time.

## Requested work

- Added `query_mode="linear_plus_nonlinear"` with a learnable Q/K/V projection.
  The mathematical projection has shape d × 3d; PyTorch stores it as (3d, d).
- Reused the existing nonlinear branch, giving effective queries
  `(X W_Q + f(X)) / 2`. The factor 1/2 is applied through attention scaling.
- Logged W_Q Frobenius norms, nonlinear weight norms, both branches' activation
  RMS, their ratio, and cosine similarity at initialization and throughout training.
- Ran linear, identity-plus-nonlinear, and learnable-linear-plus-nonlinear modes
  at two sizes with matched data, token order, and shared initial parameters.
- Evaluated the trained models with nonlinear multipliers 0, 0.25, 0.5, 0.75, and 1.

## Validation results

Lower cross entropy is better. Each run used 100,007,936 training tokens,
seed 42, and the same 131,072 held-out validation tokens.

| Mode | Small parameters | Small loss | Base parameters | Base loss |
|---|---:|---:|---:|---:|
| Linear (`original`) | 45,160,960 | 4.65323 | 124,373,760 | 4.33737 |
| Identity + nonlinear (`residual_gelu`) | 45,167,104 | 4.65941 | 124,392,192 | 4.36147 |
| Learnable linear + nonlinear | 46,739,968 | **4.60419** | 131,470,080 | **4.31429** |

The new mode had the lowest validation loss in both pilot comparisons.
Its cross-entropy reduction versus linear was 0.04905 at the small size
and 0.02308 at the base size.

## Contribution norms and ablations

Final activation RMS ratios `RMS(f(X)) / RMS(X W_Q)` varied across layers:

| Measurement | Small (6 layers) | Base (12 layers) |
|---|---:|---:|
| Nonlinear / linear activation RMS range | 0.204–1.497 | 0.248–1.394 |
| W_Q Frobenius norm range | 10.734–15.549 | 15.385–19.863 |
| Full model validation loss | 4.60419 | 4.31429 |
| Loss with nonlinear branch disabled | 5.14789 | 4.79561 |
| Loss increase after disabling branch | +0.54370 | +0.48131 |

The nonlinear contribution remains substantial in some layers, while the
linear contribution is larger in others. Removing the nonlinear branch
hurts both trained models under the fixed-scale ablation.

This establishes that these trained models use the branch. It does not
establish that nonlinear functions are necessary: the branch might also
learn approximately linear behavior, and removing it changes the attention
logits. Its final LayerNorm also constrains output magnitude. Norm ratios
are contribution measurements, not percentages of useful nonlinear information.

These are one-seed, 100M-token pilot results. The new mode has more parameters
and compute than the baselines. Longer multi-seed runs, a parameter-matched
linear control, and analysis of the branch's genuinely nonlinear component
would be needed for a stronger scientific conclusion.

## Review materials

- [Training protocol and commands](../../training/README.md)
- [Model implementation](../../training/model.py)
- [All final losses and ablations](summary.csv)
- [Pilot overview graph](pilot_overview.png)
- [Validation curves](validation_loss.png)
- [Small-model norm trajectories](small_linear_plus_nonlinear/norm_ratios.png)
- [Base-model norm trajectories](base_linear_plus_nonlinear/norm_ratios.png)
- [Small-model raw norms](small_linear_plus_nonlinear/query_norms.csv)
- [Base-model raw norms](base_linear_plus_nonlinear/query_norms.csv)

Code commit: `facc7ac` on `codex/linear-plus-nonlinear`, based on upstream
`b403f4cdd7b6cfc9cc0e50bbcd1bc3a23a97bb37`. The standalone model differs from
the notebook in the new mode and the manual attention scaling fix; the
notebook is unchanged. The runner and diagnostics are separate additions
because the branch did not include a runnable training loop.

Five correctness tests passed, including legacy-mode equivalence, explicit
query-formula equivalence, gradient flow, matched initialization, and
diagnostic/ablation/checkpoint behavior. A base-model GPU smoke test and
checkpoint reload reproduced the same evaluation results.

This directory includes configs, metrics, norm CSVs, final results, and plots.
Full optimizer checkpoints remain on the GPU host, outside Git.
Regenerate the overview graph with:

```bash
python training/plot_pilot_overview.py experiments/linear_query_pilot_seed42
```

![Pilot comparison, contribution norms, and ablations](pilot_overview.png)
