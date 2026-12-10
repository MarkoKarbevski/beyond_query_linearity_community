# Training throughput on the existing A100

Measured on 10 December 2026 with PyTorch 2.7.0/CUDA 12.8 and an NVIDIA A100-SXM4-40GB. Each optimizer update uses 12 sequences per microbatch, 40 accumulation steps, and context 1,024: 491,520 tokens. Architecture, BF16 autocast, fused AdamW, gradient clipping and data loader are unchanged. Timings use two warmup updates followed by the median of five full updates on OpenWebText. The short benchmark uses a fixed learning rate of 6e-4; it is not a replacement training run.

| Model | Eager seconds/update | Compile model | Compile loss only | Compile loss with precision casts | Throughput gain for selected option |
|---|---:|---:|---:|---:|---:|
| small residual_gelu | 1.9591 | 1.1490 | 1.0828 | 1.0863 | 1.80x |
| base linear_plus_nonlinear | 4.3450 | 2.8803 | 2.8205 | 2.8282 | 1.54x |

The selected option compiles a function that returns only loss and enables `emulate_precision_casts`. It reduces measured time per update by approximately 45% for small and 35% for base. Compiler startup took 13.3 and 24.6 seconds in the recorded precision-cast trials. Data preparation accounted for under 1% of eager update time. These are short steady-state measurements on two representative models; other query modes and wider feed-forward controls have not each been benchmarked.

The live training process was temporarily suspended for uncontended timing, then resumed by a bounded supervisor with an independent resume watchdog. It retained its GPU allocations, so the benchmark process shared memory capacity but did not contend for computation. The operational pause intervals are retained in runtime logs; live-run wall-clock timing can include those pauses.

## Numerical checks

Each comparison uses identical parameters and input tokens. At initialization, absolute loss differences were 0.00000286 (small) and 0.00011158 (base), with approximately 0.25% relative L2 gradient differences. The saved small residual_gelu checkpoint at step 2,000 was also checked on a fixed validation microbatch:

| Check | Eager repeat | Selected compiled option |
|---|---:|---:|
| Reference loss | 3.98126888 | 3.98126888 |
| Compared loss | 3.98126888 | 3.98108196 |
| Absolute loss difference | 0 | 0.00018692 |
| Relative L2 gradient difference | 0.5051% | 1.4264% |
| Maximum absolute gradient difference | 0.000003815 | 0.000004917 |

Compilation is not bitwise equivalent to eager execution. Preserving precision casts retains explicit BF16 rounding boundaries but does not eliminate differences from fused operations and reductions. These short checks establish finite, numerically close losses and gradients; they do not prove identical long-run convergence or final model rankings. The baseline repeat also shows existing nondeterminism. The optimizer, model definitions, experimental budgets and evaluation path remain unchanged.

## Execution and resume

The runner exposes `--compile-loss-only` and `--compile-preserve-precision`. The queue forwards these options and records them separately from the scientific configuration. The training script also requires `--compile`; the queue supplies it automatically.

A resumed experiment rejects backend changes unless `--allow-execution-change` is provided. An allowed switch records the checkpoint step, old/new compiler settings, source commits and timestamp in `config.json` and subsequent checkpoint metadata. Model, data, effective batch, seed, learning rate, warmup and step-count checks remain enforced. Old metadata's missing `linear_query_norm` is interpreted as `none`; legacy diagnostics retain their original CSV column order.

The isolated compiler dependency overlay contains NetworkX 3.4.2 and SymPy 1.13.3. It resolves compiler-import failures from the server's older packages without upgrading the existing training virtualenv, PyTorch, NumPy or CUDA. Launch compiled jobs with this overlay on `PYTHONPATH` and a persistent `TORCHINDUCTOR_CACHE_DIR`.

The test suite passed 19 tests, with one existing GPU smoke test skipped while live training used the GPU. Separate GPU loss/gradient and throughput checks are recorded in the accompanying JSON files. Evaluation, nonlinear ablations and norm collection continue through the eager model.

## Server execution restored to the original implementation

At 07:46 UTC on 10 December 2026, small_residual_gelu resumed from update 2,724 using the selected compiler options. At the user's request to preserve the original execution, compilation was disabled again at 08:19 UTC. These benchmark options are no longer used by either production queue.

The current run was restored from its untouched, uncompiled `step_002000.pt`, including model, optimizer, data-sampler and CPU/CUDA RNG states. Its SHA256 is `7c325bdee66f0115bf4ec17307d8946465a9b78e2bebafd39f7283a3c436b5b2`. All later metrics and norm records were removed from the canonical run after archiving the complete pre-rollback run at `/home/ubuntu/query_throughput_experiment/runs/rollback_20261210T081920Z`. The archive also contains the previous stdout logs, queue states and rollback audit. The two completed result files passed unchanged SHA256 checks. No normalized-query or D2Z runs were added.

The six-run queue again uses `/home/ubuntu/beyond_query_linearity_community` at commit `438f9f0c813bb03fe02266f907e83a48b39c90d5`. The wider-MLP queue again uses `/home/ubuntu/d2z_query_experiment` at commit `f2bf7ea4aff9ff6c3d87f2681965b902c5033af2`. Both use the original virtualenv without the compiler dependency overlay. Model definitions, batches, data, seed, BF16 precision, optimizer, learning-rate schedule and evaluation are unchanged from before the compilation experiment. Original GPU nondeterminism still applies; this restores the implementation and saved state without promising bitwise replay.

To restart a stopped main queue:

```bash
cd /home/ubuntu/beyond_query_linearity_community
unset PYTHONPATH TORCHINDUCTOR_CACHE_DIR TORCHINDUCTOR_COMPILE_THREADS TORCHINDUCTOR_EMULATE_PRECISION_CASTS
/home/ubuntu/venvs/linear-query/bin/python -u training/run_long_queue.py \
  --config /home/ubuntu/beyond_query_linearity_community/training/configs/linear_query_20k.json \
  --output /home/ubuntu/beyond_query_linearity_community/runs/long20k_seed42 \
  --data /home/ubuntu/beyond_query_linearity_community/data/owt_full \
  --resume
```

The wider-MLP queue must use its original runner at `/home/ubuntu/d2z_query_experiment/training/run_long_queue.py`, with the same cleared environment, config `/home/ubuntu/d2z_query_experiment/training/configs/linear_wide_mlp_20k.json`, output `/home/ubuntu/d2z_query_experiment/runs/wide_mlp20k_seed42`, and `--wait-for-queue /home/ubuntu/beyond_query_linearity_community/runs/long20k_seed42/queue_status.json`. Pass `--resume` without compiler flags. Start its watcher after the main queue reports a healthy state. Restart only stopped queues; the tmux sessions are `query-long20k` and `query-wide20k`.

References: [PyTorch 2.7 torch.compile](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html), [precision-cast option in PyTorch 2.7](https://github.com/pytorch/pytorch/blob/v2.7.0/torch/_inductor/config.py#L531-L541), [numerical accuracy](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html).
