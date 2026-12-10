import argparse
import contextlib
import csv
import hashlib
import json
import math
import shutil
import signal
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from query_diagnostics import QueryDiagnostics, nonlinear_multiplier


SIZES = {"small": (6, 512, 8), "base": (12, 768, 12)}
MODES = ("original", "residual_gelu", "linear_plus_nonlinear")
LINEAR_QUERY_NORMS = ("none", "layernorm")


def make_config(size, mode, block_size=1024, linear_query_norm="none", attention_scale=None,
                mlp_multiplier=4.0):
    layers, width, heads = SIZES[size]
    hidden_size = width * mlp_multiplier
    if not math.isfinite(hidden_size) or hidden_size <= 0 or not float(hidden_size).is_integer():
        raise ValueError("mlp_multiplier must produce a positive integer hidden width")
    scale = 1.0 / math.sqrt(width // heads)
    if mode in ("residual_gelu", "linear_plus_nonlinear"):
        scale *= 0.5
    if attention_scale is not None:
        if not math.isfinite(attention_scale) or attention_scale <= 0:
            raise ValueError("attention_scale must be finite and positive")
        scale = attention_scale
    return GPTConfig(n_layer=layers, n_embd=width, num_heads=heads,
                     head_size=width // heads, mlp_hidden_size=int(hidden_size),
                     block_size=block_size, query_mode=mode, scale=scale, linear_query_norm=linear_query_norm,
                     dropout=0.0, bias=False, tie_weights=True)


@torch.no_grad()
def matched_initialization(model, seed):
    def normal(tensor, name, std):
        key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")
        generator = torch.Generator(device=tensor.device).manual_seed((key + seed) % (2**63 - 1))
        tensor.normal_(0, std, generator=generator)

    for name, parameter in model.named_parameters():
        if name.endswith("c_attn.weight"):
            labels = ("k", "v") if model.config.query_mode == "residual_gelu" else ("q", "k", "v")
            for label, part in zip(labels, parameter.split(model.config.n_embd, dim=0)):
                normal(part, name + "." + label, 0.02)
        elif parameter.ndim >= 2:
            std = 0.02 / math.sqrt(2 * model.config.n_layer) if name.endswith("c_proj.weight") else 0.02
            normal(parameter, name, std)
        elif name.endswith("bias"):
            parameter.zero_()
        else:
            parameter.fill_(1)


class Batches:
    def __init__(self, path, block_size, seed):
        self.data = np.memmap(path, dtype="<u2", mode="r")
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation((len(self.data) - 1) // block_size)
        self.position = 0

    def next(self, batch_size):
        if self.position + batch_size > len(self.order):
            self.order = self.rng.permutation(len(self.order))
            self.position = 0
        starts = self.order[self.position:self.position + batch_size] * self.block_size
        self.position += batch_size
        chunks = np.stack([self.data[start:start + self.block_size + 1] for start in starts]).astype(np.int64)
        x = torch.from_numpy(chunks[:, :-1].copy()).pin_memory().to("cuda", non_blocking=True)
        y = torch.from_numpy(chunks[:, 1:].copy()).pin_memory().to("cuda", non_blocking=True)
        return x, y

    def state_dict(self):
        return dict(rng=self.rng.bit_generator.state, order=self.order, position=self.position)

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.order, self.position = state["order"], state["position"]


def append_json(path, row):
    with path.open("a") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")


def append_csv(path, rows):
    if not rows:
        return
    exists = path.exists()
    fields = list(rows[0])
    if exists:
        with path.open(newline="") as handle:
            fields = next(csv.reader(handle))
        if any(not set(fields).issubset(row) for row in rows):
            raise ValueError("Diagnostics no longer supply the existing CSV columns")
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def trim_logs_to_checkpoint(output, step):
    metrics = output / "metrics.jsonl"
    if metrics.exists():
        lines = [line for line in metrics.read_text().splitlines() if json.loads(line)["step"] <= step]
        temporary = metrics.with_suffix(".jsonl.partial")
        temporary.write_text("\n".join(lines) + ("\n" if lines else ""))
        temporary.replace(metrics)
    norms = output / "query_norms.csv"
    if norms.exists():
        with norms.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames
            rows = [row for row in reader if int(row["step"]) <= step]
        temporary = norms.with_suffix(".csv.partial")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(norms)


@torch.no_grad()
def evaluate(model, args, step, diagnostics=False, alpha=1.0):
    model.eval()
    batches = Batches(args.data / "val.bin", args.block_size, 1729)
    monitor = QueryDiagnostics(model) if diagnostics else contextlib.nullcontext()
    losses = []
    with nonlinear_multiplier(model, alpha), monitor as collected:
        for _ in range(args.eval_batches):
            x, y = batches.next(args.micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            losses.append(loss.float())
    loss = torch.stack(losses).mean().item()
    if not math.isfinite(loss):
        raise FloatingPointError(f"Non-finite evaluation loss at step {step}")
    rows = collected.rows(step) if diagnostics else []
    model.train()
    return loss, rows


def learning_rate(step, total_steps, warmup, peak, minimum):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup - 1))
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def training_plan(args):
    for name in ("micro_batch", "accumulation", "block_size", "eval_every", "eval_batches", "log_every"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    tokens_per_step = args.micro_batch * args.accumulation * args.block_size
    if args.steps is not None:
        if args.tokens is not None:
            raise ValueError("Specify --steps or --tokens, not both")
        total_steps = args.steps
    else:
        total_steps = math.ceil((args.tokens if args.tokens is not None else 100_000_000) / tokens_per_step)
    if total_steps <= 0 or not 0 <= args.warmup < total_steps:
        raise ValueError("Require positive steps and 0 <= warmup < total steps; warmup is never shortened")
    if not 0 <= args.min_lr <= args.lr or args.lr <= 0:
        raise ValueError("Require 0 <= min_lr <= lr and lr > 0")
    return total_steps, tokens_per_step


def execution_settings(args):
    return {key: bool(args.get(key, False)) for key in
            ("compile", "compile_loss_only", "compile_preserve_precision")}


def check_resume_metadata(old, current, allow_execution_change=False):
    for key in ("model", "total_steps", "tokens_per_step", "data"):
        previous = old[key]
        if key == "model":
            previous = dict(previous)
            previous.setdefault("linear_query_norm", "none")
        if previous != current[key]:
            raise ValueError(f"Resume mismatch: {key}")
    for key in ("seed", "lr", "min_lr", "warmup"):
        if old["args"][key] != current["args"][key]:
            raise ValueError(f"Resume mismatch: {key}")
    changed = execution_settings(old["args"]) != execution_settings(current["args"])
    if changed and not allow_execution_change:
        raise ValueError("Resume mismatch: compiler execution; use --allow-execution-change to record the switch")
    return changed


def train(args):
    total_steps, tokens_per_step = training_plan(args)
    if (getattr(args, "compile_loss_only", False) or getattr(args, "compile_preserve_precision", False)) and not args.compile:
        raise ValueError("Compiler options require --compile")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    config = make_config(args.size, args.mode, args.block_size, args.linear_query_norm,
                         getattr(args, "attention_scale", None), getattr(args, "mlp_multiplier", 4.0))
    config.batch_size = args.micro_batch
    config.accumulation_size = args.accumulation
    config.warmup_iters = args.warmup
    config.max_iters = total_steps
    config.lr_decay_iters = total_steps
    config.learning_rate = args.lr
    config.min_lr = args.min_lr
    config.save_checkpoint_steps = args.keep_steps
    model = GPT(config).cuda()
    matched_initialization(model, args.seed)
    optimizer = model.configure_optimizers(config.weight_decay, args.lr, (0.9, 0.95), "cuda")
    batches = Batches(args.data / "train.bin", args.block_size, args.seed)
    checkpoint_path = args.output / "latest.pt"
    metadata_path = args.output / "config.json"
    resume_step = 0
    cumulative_training_seconds = 0.0
    metadata = dict(args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    model=asdict(config), parameters=sum(p.numel() for p in model.parameters()),
                    non_embedding_parameters=sum(p.numel() for n, p in model.named_parameters()
                                                 if n not in ("transformer.wte.weight", "transformer.wpe.weight")),
                    total_steps=total_steps, tokens_per_step=tokens_per_step,
                    actual_tokens=total_steps * tokens_per_step,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(),
                    git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in Path(__file__).parent.glob("*.py")},
                    data=json.loads((args.data / "manifest.json").read_text()))
    if args.resume and checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=False)
        old = checkpoint["metadata"]
        execution_changed = check_resume_metadata(old, metadata, getattr(args, "allow_execution_change", False))
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        batches.load_state_dict(checkpoint["batches"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state(checkpoint["cuda_rng"].cpu())
        resume_step = checkpoint["step"]
        cumulative_training_seconds = checkpoint["training_seconds"]
        metadata["execution_history"] = list(old.get("execution_history", []))
        if execution_changed:
            metadata["execution_history"].append(dict(
                step=resume_step, previous=execution_settings(old["args"]),
                current=execution_settings(metadata["args"]), previous_git_commit=old.get("git_commit"),
                git_commit=metadata["git_commit"], utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
        del checkpoint
        trim_logs_to_checkpoint(args.output, resume_step)
    elif metadata_path.exists():
        raise FileExistsError(f"Existing run: {args.output}; use --resume or a new output")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2), flush=True)
    def loss_only(x, y):
        return None, model(x, y)[1]

    target = loss_only if getattr(args, "compile_loss_only", False) else model
    compiled_model = torch.compile(target, options={
        "emulate_precision_casts": getattr(args, "compile_preserve_precision", False)
    }) if args.compile else model
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save(step):
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                     batches=batches.state_dict(), metadata=metadata,
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                     training_seconds=cumulative_training_seconds)
        temporary = checkpoint_path.with_suffix(".pt.partial")
        torch.save(state, temporary)
        temporary.replace(checkpoint_path)
        if step in args.keep_steps:
            retained = args.output / f"step_{step:06d}.pt"
            if not retained.exists():
                partial = retained.with_suffix(".pt.partial")
                shutil.copyfile(checkpoint_path, partial)
                partial.replace(retained)

    def validate(step):
        loss, rows = evaluate(model, args, step, diagnostics=True)
        append_csv(args.output / "query_norms.csv", rows)
        row = dict(event="validation", step=step, tokens=step * tokens_per_step, loss=loss)
        append_json(args.output / "metrics.jsonl", row)
        print(json.dumps(row), flush=True)
        return loss

    if resume_step == 0 and not (args.resume and checkpoint_path.exists()):
        validate(0)
        save(0)
    model.train()
    window_start = time.perf_counter()
    window_tokens = 0
    for step in range(resume_step, total_steps):
        torch.cuda.synchronize()
        started = time.perf_counter()
        lr = learning_rate(step, total_steps, args.warmup, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = torch.zeros((), device="cuda")
        for _ in range(args.accumulation):
            x, y = batches.next(args.micro_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = compiled_model(x, y)
            accumulated_loss += loss.detach().float() / args.accumulation
            (loss / args.accumulation).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        cumulative_training_seconds += duration
        completed = step + 1
        window_tokens += tokens_per_step
        if completed % args.log_every == 0 or completed == 1:
            elapsed = time.perf_counter() - window_start
            row = dict(event="train", step=completed, tokens=completed * tokens_per_step,
                       loss=accumulated_loss.item(), lr=lr, grad_norm=grad_norm.item(),
                       step_seconds=duration, tokens_per_second=window_tokens / elapsed,
                       training_seconds=cumulative_training_seconds,
                       peak_memory_gb=torch.cuda.max_memory_allocated() / 2**30)
            append_json(args.output / "metrics.jsonl", row)
            print(json.dumps(row), flush=True)
            window_start, window_tokens = time.perf_counter(), 0
        if completed % args.eval_every == 0 or completed == total_steps or completed in args.keep_steps or stop:
            validate(completed)
            save(completed)
            window_start, window_tokens = time.perf_counter(), 0
        if stop:
            print("Stopped after saving checkpoint", flush=True)
            return
    ablations = []
    for alpha in ([0.0, 0.25, 0.5, 0.75, 1.0] if args.mode != "original" else [1.0]):
        loss, _ = evaluate(model, args, total_steps, alpha=alpha)
        ablations.append(dict(alpha=alpha, validation_loss=loss))
    result = dict(status="complete", step=total_steps, tokens=total_steps * tokens_per_step,
                  training_seconds=cumulative_training_seconds, ablations=ablations,
                  parameters=metadata["parameters"], size=args.size, mode=args.mode, seed=args.seed,
                  linear_query_norm=args.linear_query_norm,
                  mlp_multiplier=getattr(args, "mlp_multiplier", 4.0))
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--linear-query-norm", choices=LINEAR_QUERY_NORMS, default="none")
    parser.add_argument("--attention-scale", type=float,
                        help="Explicit attention-logit scale; otherwise retain each query mode's default")
    parser.add_argument("--mlp-multiplier", type=float, default=4.0,
                        help="Transformer feed-forward hidden width divided by embedding width")
    parser.add_argument("--data", type=Path, default=Path("data/owt_pilot"))
    parser.add_argument("--output", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--tokens", type=int)
    budget.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--keep-steps", type=int, nargs="*", default=[])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-loss-only", action="store_true")
    parser.add_argument("--compile-preserve-precision", action="store_true")
    parser.add_argument("--allow-execution-change", action="store_true")
    parser.add_argument("--resume", action="store_true")
    train(parser.parse_args())
