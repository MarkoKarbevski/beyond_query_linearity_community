# Linear-query control with a 4.5x feed-forward MLP

This control keeps learned linear Q/K/V projections and widens the transformer's feed-forward MLP from `4*d` to `4.5*d`. It adds no nonlinear query branch. The feed-forward GELU remains present, as in the original transformer.

| Size | Standard MLP width | Wider MLP width | Standard linear parameters | Wider linear parameters | Wq + nonlinear parameters |
|---|---:|---:|---:|---:|---:|
| small | 2,048 | 2,304 | 45,160,960 | 46,733,824 | 46,739,968 |
| base | 3,072 | 3,456 | 124,373,760 | 131,451,648 | 131,470,080 |

Widening the two feed-forward matrices by `0.5*d` adds `d*d` weights per block. This matches the two nonlinear-query matrices with bottleneck width `d/2`. The nonlinear-query model still has `2*d` more normalization parameters per block: 6,144 total for small and 18,432 for base. The control is therefore nearly parameter-matched, rather than an exact match.

Compare original 4x, original 4.5x, and Wq + nonlinear 4x at matching steps, with identity + nonlinear 4x as the existing fourth comparison. This tests whether allocating the extra parameters to the feed-forward network explains the gain. A single seed does not establish the final ranking.

## Current 20k comparison

`configs/linear_wide_mlp_20k.json` adds two runs, small and base, with the existing settings: 20,000 updates, 2,000 warmup, cosine LR 6e-4 to 6e-5, weight decay 0.1, seed 42, BF16, 491,520 tokens per update, and the same OpenWebText data and validation blocks. Linear-query attention scale and normalization remain unchanged. Query-mode defaults retain the 4x MLP unless `--mlp-multiplier` is supplied.

Use an independent output directory and wait for the existing queue:

```bash
/home/ubuntu/venvs/linear-query/bin/python -u training/run_long_queue.py \
  --config training/configs/linear_wide_mlp_20k.json \
  --output runs/wide_mlp20k_seed42 \
  --data /home/ubuntu/beyond_query_linearity_community/data/owt_full \
  --wait-for-queue /home/ubuntu/beyond_query_linearity_community/runs/long20k_seed42/queue_status.json \
  --resume
```

The new run names end in `_mlp4p5x`. Model metadata records the exact hidden width and the resume check rejects a changed width. Metrics, checkpoints, and norm logs remain separate from the existing runs. Unchanged parameter tensors use identical keyed initialization; widened MLP tensors are initialized with the original initialization rule.

## D2Z follow-up

Every prepared D2Z LR now includes original 4x, original 4.5x, residual_gelu 4x, and linear_plus_nonlinear 4x. A three-LR sweep therefore contains 12 runs. The 20k/60k D2Z budget remains a separate selection. If it is launched after this control, wait for this control's `runs/wide_mlp20k_seed42/queue_status.json` to complete so the GPU queues cannot overlap.
