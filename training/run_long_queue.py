import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from run_query_pilot import LINEAR_QUERY_NORMS, MODES, SIZES, make_config, training_plan


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run(args):
    root = Path(__file__).resolve().parents[1]
    config = json.loads(args.config.read_text())
    total_steps, tokens_per_step = training_plan(argparse.Namespace(tokens=None, **config))
    if config["warmup"] != 2000 or total_steps not in (20000, 60000):
        raise ValueError("Long-run configs must use 20k/60k steps and exactly 2k warmup")
    if config["micro_batch"] * config["accumulation"] != 480 or config["block_size"] != 1024:
        raise ValueError("Long-run configs must match the 480-sequence notebook batch and 1024 context")
    if not config["sizes"] or any(size not in SIZES for size in config["sizes"]):
        raise ValueError("Unknown or empty model sizes")
    if not config["modes"] or any(mode not in MODES for mode in config["modes"]):
        raise ValueError("Unknown or empty query modes")
    query_norm = config.get("linear_query_norm", "none")
    if query_norm not in LINEAR_QUERY_NORMS:
        raise ValueError("Unknown linear query norm")
    if query_norm != "none" and any(mode not in ("original", "linear_plus_nonlinear") for mode in config["modes"]):
        raise ValueError("Normalized query comparisons require original or linear_plus_nonlinear modes")
    output, data = args.output.resolve(), args.data.resolve()
    jobs = []
    variants = []
    for mode in config["modes"]:
        multipliers = [config.get("mlp_multiplier", 4.0)]
        if mode == "original":
            multipliers = config.get("linear_mlp_multipliers", multipliers)
        if not multipliers or len(set(multipliers)) != len(multipliers):
            raise ValueError("MLP multipliers must be nonempty and unique")
        variants.extend((mode, multiplier) for multiplier in multipliers)
    for size in config["sizes"]:
        for mode, mlp_multiplier in variants:
            make_config(size, mode, config["block_size"], query_norm, config.get("attention_scale"), mlp_multiplier)
            name = f"{size}_{mode}"
            if query_norm != "none":
                name += "_" + query_norm
            if mlp_multiplier != 4.0:
                name += "_mlp" + f"{mlp_multiplier:g}".replace(".", "p") + "x"
            command = [sys.executable, "-u", str(root / "training/run_query_pilot.py"),
                       "--size", size, "--mode", mode, "--linear-query-norm", query_norm,
                       "--mlp-multiplier", str(mlp_multiplier),
                       "--data", str(data), "--output", str(output / name)]
            for key in ("steps", "warmup", "micro_batch", "accumulation", "block_size", "lr", "min_lr",
                        "eval_every", "eval_batches", "log_every", "seed"):
                command += ["--" + key.replace("_", "-"), str(config[key])]
            command += ["--keep-steps", *map(str, config["keep_steps"])]
            if config.get("attention_scale") is not None:
                command += ["--attention-scale", str(config["attention_scale"])]
            if args.resume:
                command += ["--resume"]
            if any(getattr(args, key, False) for key in ("compile", "compile_loss_only", "compile_preserve_precision")):
                command += ["--compile"]
            if getattr(args, "compile_loss_only", False):
                command += ["--compile-loss-only"]
            if getattr(args, "compile_preserve_precision", False):
                command += ["--compile-preserve-precision"]
            if getattr(args, "allow_execution_change", False):
                command += ["--allow-execution-change"]
            jobs.append(dict(name=name, status="pending", command=command))
    state = dict(status="pending", created_utc=utc_now(), config=config, tokens_per_step=tokens_per_step,
                 tokens_per_run=total_steps * tokens_per_step, jobs=jobs,
                 execution=dict(compile=any(getattr(args, key, False) for key in
                                            ("compile", "compile_loss_only", "compile_preserve_precision")),
                                compile_loss_only=getattr(args, "compile_loss_only", False),
                                compile_preserve_precision=getattr(args, "compile_preserve_precision", False)))
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "queue_status.json"
    if status_path.exists():
        previous = json.loads(status_path.read_text())
        if not args.resume or previous["config"] != config:
            raise ValueError("Existing experiment requires --resume and an identical config")
        for old_job, job in zip(previous["jobs"], jobs):
            if old_job["name"] != job["name"]:
                raise ValueError("Run order changed")
            for key in ("started_utc", "finished_utc"):
                if key in old_job:
                    job[key] = old_job[key]

    def save():
        temporary = status_path.with_suffix(".json.partial")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(status_path)

    try:
        if args.wait_for_queue:
            state.update(status="waiting_for_previous_experiment", waiting_for_queue=str(args.wait_for_queue.resolve()))
            save()
            while True:
                previous = json.loads(args.wait_for_queue.read_text())
                if previous["status"] == "complete":
                    break
                if previous["status"] == "failed":
                    raise RuntimeError("Previous experiment failed; refusing to start the next GPU queue")
                time.sleep(30)
        if args.wait_for_data_session:
            state["status"] = "waiting_for_data_preparation"
            save()
            while subprocess.run(["tmux", "has-session", "-t", args.wait_for_data_session],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                time.sleep(30)
        if args.prepare_data:
            state["status"] = "preparing_or_verifying_data"
            save()
            command = [sys.executable, "-u", str(root / "training/prepare_owt.py"), "--output", str(data),
                       "--revision", config["dataset_revision"], "--seed", str(config["seed"])]
            with (output / "data_preparation.log").open("a") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest = json.loads((data / "manifest.json").read_text())
        if not manifest.get("all_training_shards") or manifest["revision"] != config["dataset_revision"]:
            raise ValueError("Refusing to run a long experiment on the pilot subset or a different dataset revision")
        state["training_corpus_tokens"] = manifest["counts"]["train"]
        state["approximate_corpus_passes"] = total_steps * tokens_per_step / manifest["counts"]["train"]
        state["status"] = "training"
        save()
        for job in jobs:
            destination = output / job["name"]
            if (destination / "result.json").exists():
                result = json.loads((destination / "result.json").read_text())
                if (not args.resume or result["step"] != total_steps or result["tokens"] != state["tokens_per_run"]
                        or result.get("linear_query_norm", "none") != query_norm):
                    raise ValueError(f"Conflicting existing result: {job['name']}")
                job["status"] = "complete"
                save()
                continue
            job.update(status="running", started_utc=job.get("started_utc", utc_now()))
            save()
            print("Starting", job["name"], flush=True)
            with (output / (job["name"] + ".log")).open("a") as log:
                result = subprocess.run(job["command"], cwd=root, stdout=log, stderr=subprocess.STDOUT)
            job["exit_code"] = result.returncode
            job["status"] = "complete" if result.returncode == 0 and (destination / "result.json").exists() else "failed"
            job["finished_utc"] = utc_now()
            save()
            if job["status"] == "failed":
                raise RuntimeError(f"Stopped after failed job: {job['name']}")
            subprocess.run([sys.executable, str(root / "training/summarize_query_pilot.py"), str(output)], check=True)
        state.update(status="complete", finished_utc=utc_now())
        save()
    except Exception as error:
        state.update(status="failed", error=str(error), failed_utc=utc_now())
        save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/owt_full"))
    parser.add_argument("--prepare-data", action="store_true")
    parser.add_argument("--wait-for-data-session")
    parser.add_argument("--wait-for-queue", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-loss-only", action="store_true")
    parser.add_argument("--compile-preserve-precision", action="store_true")
    parser.add_argument("--allow-execution-change", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())
