# D2Z query comparison

Prepared on 10 December 2026 from the [community experiment tracker](https://docs.google.com/spreadsheets/d/1eCWNugSJuLLBuFr4IjQ1NoqlGQGlSoK9ukHGbA1_jiU/edit?gid=448250303#gid=448250303). These configs are independent runs from scratch. Preparing them does not enqueue training.

The matching tracker architecture is the runner's **base** size: 12 layers, width 768, 12 heads, context 1024, and tied embeddings. It differs from the 6-layer, width-512 small models currently being compared.

## Recorded reference results

Lowest recorded final losses among the tied-embedding D2Z original and residual_gelu runs at each matching budget:

| Steps | Query mode | Peak LR | Minimum LR | Attention scale | Final validation loss |
|---|---|---:|---:|---:|---:|
| 20,000 | original | 0.006 | 0 | 0.125 | 2.9651 |
| 20,000 | residual_gelu | 0.006 | 0 | 0.125 | 2.9564 |
| 60,000 | original | 0.004 | 0 | 0.125 | 2.8848 |
| 60,000 | residual_gelu | 0.004 | 0 | 0.125 | 2.8742 |

The 60k nonlinear run's best intermediate loss is 2.8738 at 58k. The table uses final losses consistently. Untied embeddings, other query architectures, and 120k/180k runs are excluded from this comparison. These are the best values recorded within that subset, not a claim of a globally optimal LR.

The tracker records FP32 for original and BF16 for residual_gelu. The new sweep uses BF16 for every mode to hold precision constant. It also uses this repository's existing OpenWebText hash split, deduplication, initialization and fixed evaluation sample, so absolute losses are not an exact reproduction of the tracker.

## Prepared sweeps

| Schedule | Peak LRs, in execution order | Runs | Training tokens per run | Total training tokens |
|---|---|---:|---:|---:|
| 20k | 0.006, 0.004, 0.008 | 12 | 9,830,400,000 | 117,964,800,000 |
| 60k | 0.004, 0.003, 0.005 | 12 | 29,491,200,000 | 353,894,400,000 |

Each LR compares original with 4x and 4.5x feed-forward MLP widths, residual_gelu with 4x, and linear_plus_nonlinear with 4x. These are proposed neighboring values, not additional measurements from the tracker. Only one budget should be selected. The tracker-best LR runs first, followed by the lower and upper neighbors. All runs use 2,000 warmup updates, cosine decay to exactly zero on the final update, weight decay 0.1, seed 42, and 12 x 40 x 1,024 = 491,520 training tokens per update. Evaluation and query-norm diagnostics run every 1,000 updates. The learnable linear-plus-nonlinear model has 131,470,080 parameters; the 4.5x linear control has 131,451,648. The other two controls each have approximately 124M parameters. See [the wider MLP control](WIDE_MLP_CONTROL.md) for the parameter accounting.

`attention_scale=0.125` is the explicit coefficient applied to the query-key dot product. For head width 64 this is `1/sqrt(64)`. It matches the best recorded D2Z nonlinear settings and doubles the temperature coefficient relative to the existing nonlinear default of `0.0625`. In the implementation, nonlinear queries are sums before this scale: `X + f(X)` or `WqX + f(X)`. Consequently this experiment does not use the earlier mean-query attention temperature. The default remains unchanged when `--attention-scale` is omitted.

These configs keep `linear_query_norm=none`. The separately implemented LayerNorm comparison is a distinct experiment and is not implicitly added to this sweep. Attention scale is saved in the model metadata and checked on resume.

## Execution

Dry-run one configuration without starting training:

```bash
python training/run_long_queue.py --config training/configs/d2z_base_20k_lr6e-3.json --output runs/d2z20k_seed42/lr6e-3 --data /home/ubuntu/beyond_query_linearity_community/data/owt_full --dry-run
```

After selecting the 20k budget, run the following sequentially in the isolated checkout. The first job waits for the two wider-MLP controls, which themselves wait for the existing six-run queue; any failed queue stops execution.

```bash
set -e
for rate in 6 4 8; do
  python -u training/run_long_queue.py \
    --config "training/configs/d2z_base_20k_lr${rate}e-3.json" \
    --output "runs/d2z20k_seed42/lr${rate}e-3" \
    --data /home/ubuntu/beyond_query_linearity_community/data/owt_full \
    --wait-for-queue /home/ubuntu/d2z_query_experiment/runs/wide_mlp20k_seed42/queue_status.json \
    --resume
done
```

For 60k, use the separate 60k configs and output directories, with rates `4 3 5`. Do not extend the 20k cosine schedule into a 60k run. Use the server's `/home/ubuntu/venvs/linear-query/bin/python` interpreter. Review the selected budget before starting the loop; these are multi-day sweeps.
