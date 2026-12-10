import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from model import GPT
from run_query_pilot import Batches, make_config, matched_initialization


def benchmark(args):
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_float32_matmul_precision("high")
    config = make_config(args.size, args.mode)
    model = GPT(config).cuda().train()
    matched_initialization(model, 42)
    checkpoint_step = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"], strict=True)
        checkpoint_step = checkpoint["step"]
        del checkpoint
    optimizer = model.configure_optimizers(0.1, 6e-4, (0.9, 0.95), "cuda")
    batches = Batches(args.data / ("val.bin" if args.verify_only else "train.bin"),
                      1024, 1729 if args.verify_only else 42)
    x, y = batches.next(12)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, reference_loss = model(x, y)
    (reference_loss / 40).backward()
    reference_loss = reference_loss.item()
    reference_gradients = {name: p.grad.detach().cpu() for name, p in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)

    def loss_only(x, y):
        return None, model(x, y)[1]

    if args.variant == "eager":
        execution = model
    elif args.variant == "compile":
        execution = torch.compile(model, options={"emulate_precision_casts": args.preserve_precision})
    else:
        execution = torch.compile(loss_only, options={"emulate_precision_casts": args.preserve_precision})
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, measured_loss = execution(x, y)
    (measured_loss / 40).backward()
    torch.cuda.synchronize()
    first_call_seconds = time.perf_counter() - started
    measured_loss = measured_loss.item()
    difference_squared, reference_squared, maximum_error = 0.0, 0.0, 0.0
    for name, parameter in model.named_parameters():
        actual = parameter.grad.detach().cpu()
        reference = reference_gradients[name]
        difference = actual - reference
        difference_squared += difference.square().sum(dtype=torch.float64).item()
        reference_squared += reference.square().sum(dtype=torch.float64).item()
        maximum_error = max(maximum_error, difference.abs().max().item())
    del reference_gradients
    equivalence = dict(reference_loss=reference_loss, measured_loss=measured_loss,
                       absolute_loss_difference=abs(measured_loss - reference_loss),
                       gradient_relative_l2=math.sqrt(difference_squared / max(reference_squared, 1e-30)),
                       gradient_max_abs_difference=maximum_error)
    print(json.dumps(dict(event="equivalence", **equivalence)), flush=True)
    if equivalence["absolute_loss_difference"] > 0.01 or equivalence["gradient_relative_l2"] > 0.05:
        raise RuntimeError("Compiled BF16 comparison exceeded the benchmark's numerical tolerance")
    if args.verify_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(checkpoint_step=checkpoint_step, equivalence=equivalence,
                                              preserve_precision=args.preserve_precision), indent=2))
        return
    batches = Batches(args.data / "train.bin", 1024, 42)
    times, preparation_times, losses = [], [], []
    for step in range(args.warmup + args.steps):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = torch.zeros((), device="cuda")
        torch.cuda.synchronize()
        started = time.perf_counter()
        preparation = 0.0
        for _ in range(40):
            prepared = time.perf_counter()
            x, y = batches.next(12)
            preparation += time.perf_counter() - prepared
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = execution(x, y)
            accumulated_loss += loss.detach().float() / 40
            (loss / 40).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        if step >= args.warmup:
            times.append(duration)
            preparation_times.append(preparation)
            losses.append(accumulated_loss.item())
        print(json.dumps(dict(event="step", step=step + 1, seconds=duration,
                              loss=accumulated_loss.item())), flush=True)
    result = dict(size=args.size, mode=args.mode, variant=args.variant, micro_batch=12,
                  preserve_precision=args.preserve_precision,
                  accumulation=40, block_size=1024, tokens_per_step=491520,
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                  first_call_seconds=first_call_seconds, equivalence=equivalence,
                  median_step_seconds=statistics.median(times), step_seconds=times,
                  median_batch_preparation_seconds=statistics.median(preparation_times),
                  training_losses=losses, peak_memory_gib=torch.cuda.max_memory_allocated() / 2**30)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.profile:
        optimizer.zero_grad(set_to_none=True)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            x, y = batches.next(12)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = execution(x, y)
            (loss / 40).backward()
        args.output.with_suffix(".profile.txt").write_text(
            profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=("small", "base"), required=True)
    parser.add_argument("--mode", choices=("original", "residual_gelu", "linear_plus_nonlinear"), required=True)
    parser.add_argument("--variant", choices=("eager", "compile", "compile_loss"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--preserve-precision", action="store_true")
    benchmark(parser.parse_args())
