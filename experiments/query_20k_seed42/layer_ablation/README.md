# Removing the nonlinear query in one layer

We used the same 16 held-out sequences as the branch plots. Each row of the [results CSV](layer_ablation.csv) gives the mean change in cross entropy from intervening in a **single** attention layer at step 20,000. Positive values mean the model predicted worse. Layer numbers start at 1. Each panel has its own vertical scale.

![Loss increase by layer, with and without restoring the original query norm](layer_ablation.png)

- **Blue** sets f(X) to zero in one layer. All other layers and the fixed division by two stay unchanged.
- **Orange** also rescales the remaining branch at each head and token to the norm of the original combined query. This preserves magnitude information from the full query.

Layer 2 showed the largest increase under direct removal in all four models. For Base WQ + nonlinear, restoring query norms still gave a larger increase at layer 2 (+0.861) than at layer 1 (+0.054) on average. Small WQ + nonlinear reversed that order under norm matching (+1.579 at layer 1 vs +0.898 at layer 2).

This measures sensitivity after training. A model retrained with fewer nonlinear layers could adapt. The two learned identity scale models were outside this four-model test. CPU FP32 results on these 16 sequences can differ from the larger BF16 validation sample.

## Per-sequence losses

| Query | Small | Base |
|---|---|---|
| Fixed identity + nonlinear | [JSON](small_residual_gelu.json) | [JSON](base_residual_gelu.json) |
| WQ + nonlinear | [JSON](small_linear_plus_nonlinear.json) | [JSON](base_linear_plus_nonlinear.json) |

## Reproduction

The [evaluation script](layer_ablation.py) imports the repository model. Run it from the repository root with the training directory on the Python path. The example uses Bash. Place the corresponding trusted checkpoint and validation file at the relative paths in the model's analysis manifest, or adjust those two paths locally. The script checks the sample hashes before evaluation.

```bash
dir=experiments/query_20k_seed42
PYTHONPATH=training python "$dir/layer_ablation/layer_ablation.py" \
  "$dir/distributions/base_linear_plus_nonlinear/analysis.json" runs/layer_check
```

[Back to the comparison](../README.md)
