import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "runs" / "pilot_seed42"
    output.mkdir(parents=True, exist_ok=True)
    state = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "jobs": []}
    for size in ("small", "base"):
        for mode in ("linear_plus_nonlinear", "original", "residual_gelu"):
            name = f"{size}_{mode}"
            destination = output / name
            job = dict(name=name, status="pending")
            state["jobs"].append(job)
    status_path = output / "queue_status.json"

    def save():
        temporary = status_path.with_suffix(".json.partial")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(status_path)

    save()
    for job in state["jobs"]:
        destination = output / job["name"]
        if (destination / "result.json").exists():
            job["status"] = "complete"
            save()
            continue
        size, mode = job["name"].split("_", 1)
        command = [sys.executable, "-u", "training/run_query_pilot.py", "--size", size,
                   "--mode", mode, "--output", str(destination), "--tokens", "100000000", "--resume"]
        job.update(status="running", started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   command=command)
        save()
        print("Starting", job["name"], flush=True)
        with (output / (job["name"] + ".log")).open("a") as log:
            result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
        job["exit_code"] = result.returncode
        job["status"] = "complete" if result.returncode == 0 and (destination / "result.json").exists() else "failed"
        job["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
        if job["status"] == "failed":
            raise SystemExit(f"Stopped after failed job: {job['name']}")
        subprocess.run([sys.executable, "training/summarize_query_pilot.py", str(output)], cwd=root, check=True)
    state["status"] = "complete"
    save()
    print("All six pilot runs completed", flush=True)


if __name__ == "__main__":
    main()
