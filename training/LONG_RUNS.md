# Longer query comparison

The first longer experiment uses the effective batch found in the model
notebook: 12 sequences per microbatch and 40 accumulation steps, each
sequence containing 1,024 tokens. There are 491,520 tokens per optimizer step.

| Configuration | Steps | Warmup steps | Training tokens per model |
|---|---:|---:|---:|
| `configs/linear_query_20k.json` | 20,000 | 2,000 | 9,830,400,000 |
| `configs/linear_query_60k.json` | 60,000 | 2,000 | 29,491,200,000 |

Both compare the same six combinations as the pilot: small and base sizes,
each with linear, identity-plus-nonlinear, and learnable-linear-plus-nonlinear
queries. Models start from scratch. Warmup reaches 6e-4 on update 2,000;
cosine decay reaches 6e-5 at the configured final update. Weight decay is
0.1. Batch, step count, and warmup match the requested longer setup; the
original repository contains several optimizer settings, so this is not
an exact reproduction of every previous checkpoint configuration.

The small architecture has 6 layers, width 512, 8 heads, and a 2,048-wide
feed-forward MLP. The base architecture has 12 layers, width 768, 12 heads,
and a 3,072-wide feed-forward MLP. Both use tied GPT-2 token embeddings,
50,304 vocabulary entries, learned positional embeddings, and zero dropout.

| Query mode | Small parameters | Base parameters |
|---|---:|---:|
| Linear | 45,160,960 | 124,373,760 |
| Identity + nonlinear | 45,167,104 | 124,392,192 |
| Learnable linear + nonlinear | 46,739,968 | 131,470,080 |

## Data and execution

`prepare_owt.py` processes every OpenWebText training shard at the same
pinned revision as the pilot, using the same GPT-2 tokenizer, document-hash
split, and exact-document deduplication. All available training documents
are retained; validation is capped at 2M tokens. Unlike the 110M-token pilot
subset, this corpus is suitable for the multi-billion-token budgets. The
final manifest records the actual corpus size, and the queue reports the
approximate number of corpus passes for each run.

Preparation commits progress after every shard. Interrupted writes are
truncated to the last committed shard when preparation resumes. Completed
data is verified by file size and SHA256 before reuse. The loader reshuffles
training blocks at each corpus pass, with the same order across query modes.

```bash
python training/test_query_modes.py
python training/test_long_training.py
python training/run_long_queue.py \
  --config training/configs/linear_query_20k.json \
  --output runs/long20k_seed42 --prepare-data --resume
```

For the independent 60k schedule, use `linear_query_60k.json` and a new
`runs/long60k_seed42` output. A completed 20k cosine schedule is not silently
extended to 60k. The 60k configuration is provided, but the first requested
run uses 20k.

`--dry-run` prints all commands and token budgets without preparing data or
training. `--wait-for-data-session NAME` waits for an already running tmux
preparation session, then verifies or resumes preparation before training.

The queue stops if a job fails and records the error in `queue_status.json`.
Each run saves `latest.pt` at initialization, every 1,000 steps, and at the
configured milestones. Additional checkpoints are retained at steps 2k,
5k, 10k, and 20k, plus 40k and 60k for the 60k configuration. All checkpoint
writes use temporary files and atomic renames. On resume, training restores
optimizer, sampler, and RNG states, and trims log entries newer than the
saved checkpoint.

Validation and norm measurements use the same 192 held-out blocks at each
evaluation (196,608 tokens), followed by the nonlinear-multiplier ablation
at the final step. The queue regenerates comparison plots after each run.

## Pilot context

The earlier pilot used only 1,526 steps, 65,536 tokens per step, 100 warmup
steps, and 100,007,936 tokens per model. Its 4.3–4.7 validation losses are
early-training measurements and should not be compared with fully trained
20k/60k checkpoints as if the training budgets were equal.

In archived pilot `config.json` files, `args`, `total_steps`, and
`tokens_per_step` are the authoritative executed settings. The nested
`model` section retained inherited notebook training defaults that the
pilot runner did not use. The long-run runner fills those fields from the
executed arguments and never shortens a requested warmup silently.

This experiment uses a new hash-based data split because the original
training indices are not available in the repository. The larger new-mode
parameter count and single seed remain limitations of the comparison.
