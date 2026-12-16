# Linear and nonlinear attention queries at 20,000 steps

Does a learned query projection benefit from adding a nonlinear branch, and could a linear query with the extra parameters spent on a wider MLP do as well?

**Small** had its lowest validation loss with WQ + nonlinear. **Base** had its lowest loss with the 4.5× MLP, just 0.00148 below WQ + nonlinear. Both variants beat the standard linear baseline at both sizes. The comparison uses one seed per setting, so the small Base gap could vary across runs.

## Final validation cross entropy

Lower is better. Percentages show the reduction relative to the standard linear model at the same size.

| Query and MLP | Small params | Small loss | Reduction | Base params | Base loss | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| Linear baseline | 45,160,960 | 3.361573 | — | 124,373,760 | 3.035495 | — |
| Fixed identity + nonlinear | 45,167,104 | 3.360721 | 0.025% | 124,392,192 | 3.034338 | 0.038% |
| Scaled identity + nonlinear | 45,170,176 | 3.360239 | 0.040% | 124,401,408 | 3.031298 | 0.138% |
| WQ + nonlinear | 46,739,968 | **3.344485** | 0.508% | 131,470,080 | 3.016086 | 0.639% |
| Linear, MLP 4.5× | 46,733,824 | 3.361257 | 0.009% | 131,451,648 | **3.014607** | 0.688% |

The wider MLP has 6,144 fewer parameters on Small and 18,432 fewer on Base than WQ + nonlinear. The models have similar parameter counts but different operations and training times. Learning s instead of fixing it to one reduced loss by 0.014% on Small and 0.100% on Base relative to fixed identity.

[Validation table every 1,000 steps](validation_every_1k.md) · [Small CSV](small_validation_every_1k.csv) · [Base CSV](base_validation_every_1k.csv) · [Run summaries and training hours](all_runs.csv)

![Validation loss and relative loss reduction for each architecture](validation_comparison.png)

## Training setup

- We trained on [OpenWebText](dataset.json) with GPT-2 tokenization and seed 42 on one A100 40 GB. The training split contains 8,859,427,055 tokens. Each model processed 9,830,400,000 token positions, so some data repeats.
- Each of 20,000 updates used 12 sequences × 40 accumulation steps × 1,024 tokens = 491,520 tokens. The learning rate warmed up linearly for 2,000 steps to 0.0006 and decayed on a cosine schedule to 0.00006.
- AdamW used betas (0.9, 0.95), weight decay 0.1 and gradient clipping at 1.0. Runs used BF16 autocast with compilation disabled. Validation used the same 16 batches of 12 sequences each, seeded with 1729, at step 0 and every 1,000 updates.
- Small uses 6 layers, width 512 and 8 heads. Base uses 12 layers, width 768 and 12 heads. The feed-forward width is 4× unless marked 4.5×.
- The linear controls use WQ X. Nonlinear variants use (L + f(X)) / 2 with L equal to X, s ⊙ X or WQ X. The learned vector s starts at ones in each layer. WQ remains trainable in the combined variant, with a joint d → 3d QKV projection. The attention scale applies the division by two once.
- f(X) uses RMSNorm, a projection to half width, GELU, a projection back to model width and LayerNorm with a learned scale. These runs used no extra normalization on WQ X. The D2Z and normalized WQ configurations have no results here.

## Branch magnitudes

For each token we computed the linear share as `‖L‖₂ / (‖L‖₂ + ‖f(X)‖₂)`. The common division by two cancels. These shares compare magnitudes and ignore alignment. They do not measure how much each branch improves prediction.

![Median linear norm share by layer on 16 fixed validation sequences](depth.png)

Each link opens four plots covering token shares, both branch norms, scale magnitudes and sequence shares, plus the underlying values. We used the same 16 validation sequences of 1,024 tokens for all six final checkpoints with CPU FP32 inference.

| Size | Histograms and samples | Layer 1 median linear share | Range of later layer medians |
|---|---|---:|---:|
| Small | [Fixed identity + nonlinear](distributions/small_residual_gelu/README.md) | 33.6% | 37.2%–48.1% |
| Small | [WQ + nonlinear](distributions/small_linear_plus_nonlinear/README.md) | 38.9% | 54.9%–62.7% |
| Small | [Scaled identity + nonlinear](distributions/small_residual_gelu_identity_scaled/README.md) | 32.1% | 30.5%–49.4% |
| Base | [Fixed identity + nonlinear](distributions/base_residual_gelu/README.md) | 24.5% | 39.0%–49.2% |
| Base | [WQ + nonlinear](distributions/base_linear_plus_nonlinear/README.md) | 38.3% | 57.5%–64.4% |
| Base | [Scaled identity + nonlinear](distributions/base_residual_gelu_identity_scaled/README.md) | 22.5% | 33.7%–48.5% |

Layer 1 has the largest median nonlinear share in five of the six models. For Base with learned identity scaling, it reaches 77.5%. For Small with learned identity scaling, layer 6 reaches 69.5%, slightly above layer 1 at 67.9%. The separate RMS plot below pools squared activations over the larger validation sample. It measures a different statistic from the median token share.

![Activation RMS ratios at the final checkpoint](final_branch_norms.png)

[Layerwise activation RMS, cosine and parameter norms every 1k](query_norms_all_checkpoints.csv) · [Final RMS ratio summaries](final_norm_summary.csv)

The training CSV uses zero-based layer indices. The plots and per-model reports start at layer 1. The CSV distinguishes the Frobenius norm of WQ weights from the RMS of WQ X. Empty cells indicate a missing branch or a diagnostic unavailable in that run.

## How much does the trained model rely on f(X)?

We evaluated (L + α f(X)) / 2 in all layers at once without retraining. Reducing α also changes query magnitude. All six nonlinear models achieved their lowest loss at α = 1 among the five settings tested.

| Size | Variant | α = 0 | 0.25 | 0.50 | 0.75 | 1 |
|---|---|---:|---:|---:|---:|---:|
| Small | Fixed identity + nonlinear | 6.15430 | 5.62098 | 4.60004 | 3.51892 | 3.36072 |
| Small | Scaled identity + nonlinear | 6.14727 | 5.61062 | 4.60359 | 3.53138 | 3.36024 |
| Small | WQ + nonlinear | 5.24070 | 4.65285 | 4.02448 | 3.44759 | 3.34448 |
| Base | Fixed identity + nonlinear | 6.46176 | 5.74076 | 4.61867 | 3.36168 | 3.03434 |
| Base | Scaled identity + nonlinear | 6.43687 | 5.63676 | 4.46974 | 3.31473 | 3.03130 |
| Base | WQ + nonlinear | 4.52656 | 3.98199 | 3.43204 | 3.07337 | 3.01609 |

[All-layer ablation CSV](nonlinear_ablations.csv)

**Removing f(X) one layer at a time** raised loss most in layer 2 for all four checkpoints tested, even though layer 1 had the largest nonlinear share in those four. Matching the original query norm per head preserved that pattern in three of four. Small WQ + nonlinear was the exception. These interventions measure the trained model's sensitivity. They cannot tell us how a model trained without that branch would perform.

![Layerwise loss increases for four checkpoints](layer_ablation/layer_ablation.png)

[Methods, per-sequence results and evaluation script](layer_ablation/README.md)

## Reproduction and scope

| Run group | Training revision | Configuration |
|---|---|---|
| Original six | [438f9f0](https://github.com/MarkoKarbevski/beyond_query_linearity_community/tree/438f9f0c813bb03fe02266f907e83a48b39c90d5) | [20k](../../training/configs/linear_query_20k.json) |
| Wider MLP | [f2bf7ea](https://github.com/MarkoKarbevski/beyond_query_linearity_community/tree/f2bf7ea4aff9ff6c3d87f2681965b902c5033af2) | [4.5×](../../training/configs/linear_wide_mlp_20k.json) |
| Learned identity scale | [71c687f](https://github.com/MarkoKarbevski/beyond_query_linearity_community/tree/71c687f80af1f8c79a66e9d222c5f1e10b8b4e31) | [Scaled identity](../../training/configs/identity_scaled_query_20k.json) |

[Training guide](../../training/LONG_RUNS.md) · [Branch analysis](../../training/inspect_query_branches.py) · [Earlier 100M-token pilot](../linear_query_pilot_seed42/README.md)

The pilot used a different training budget and is separate from the ten runs above. The analysis manifests contain sample offsets and hashes with portable checkpoint and data paths. The repository excludes model checkpoints and corpus text.
