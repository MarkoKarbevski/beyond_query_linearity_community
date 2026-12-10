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

## Activation on the experiment server

At 07:46 UTC on 10 December 2026, small_residual_gelu resumed from its freshly saved checkpoint at update 2,724 using the selected compiler options. The original six-run queue and the two wider-MLP controls both use the optimized runner. SHA256 checks confirmed that the two already completed result files were unchanged. No normalized-query or D2Z runs were added to the queues.

The production code checkout is `/home/ubuntu/query_throughput_experiment`, while the existing output directories stay in place. To restart a stopped queue, use the new runner and compiler overlay rather than the older source checkout:

```bash
cd /home/ubuntu/query_throughput_experiment
export PYTHONPATH="$PWD/runs/throughput/compiler_dependencies"
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/throughput/compiler_cache"
export TORCHINDUCTOR_COMPILE_THREADS=4
/home/ubuntu/venvs/linear-query/bin/python -u training/run_long_queue.py \
  --config /home/ubuntu/beyond_query_linearity_community/training/configs/linear_query_20k.json \
  --output /home/ubuntu/beyond_query_linearity_community/runs/long20k_seed42 \
  --data /home/ubuntu/beyond_query_linearity_community/data/owt_full \
  --resume --compile-loss-only --compile-preserve-precision --allow-execution-change
```

The wider-MLP queue uses the same environment and flags with config `/home/ubuntu/d2z_query_experiment/training/configs/linear_wide_mlp_20k.json`, output `/home/ubuntu/d2z_query_experiment/runs/wide_mlp20k_seed42`, and `--wait-for-queue /home/ubuntu/beyond_query_linearity_community/runs/long20k_seed42/queue_status.json`. Restart only stopped queues; the active tmux sessions are `query-long20k` and `query-wide20k`.

References: [PyTorch 2.7 torch.compile](https://docs.pytorch.org/docs/2.7/generated/torch.compile.html), [precision-cast option in PyTorch 2.7](https://github.com/pytorch/pytorch/blob/v2.7.0/torch/_inductor/config.py#L531-L541), [numerical accuracy](https://docs.pytorch.org/docs/2.7/notes/numerical_accuracy.html).
