import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def summarize(root):
    root = Path(root)
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for run in sorted(root.iterdir()):
        if not (run / "config.json").exists():
            continue
        config = json.loads((run / "config.json").read_text())
        args = config["args"]
        query_norm = args.get("linear_query_norm", "none")
        mlp_multiplier = args.get("mlp_multiplier", 4.0)
        identity_scale = args.get("learnable_identity_scale", False)
        label = args["mode"] + (f" ({query_norm})" if query_norm != "none" else "")
        if identity_scale:
            label += " (learned identity scale)"
        if mlp_multiplier != 4.0:
            label += f" (MLP {mlp_multiplier:g}x)"
        points = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        points = [point for point in points if point["event"] == "validation"]
        axis = axes[0 if args["size"] == "small" else 1]
        axis.plot([p["tokens"] / 1e6 for p in points], [p["loss"] for p in points], label=label)
        if (run / "result.json").exists():
            result = json.loads((run / "result.json").read_text())
            for ablation in result["ablations"]:
                summary.append(dict(size=args["size"], mode=args["mode"], seed=args["seed"],
                                    linear_query_norm=query_norm,
                                    learnable_identity_scale=identity_scale,
                                    mlp_multiplier=mlp_multiplier,
                                    parameters=result["parameters"], tokens=result["tokens"],
                                    training_hours=result["training_seconds"] / 3600, **ablation))
        with (run / "query_norms.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        if args["mode"] != "original" and rows:
            normfig, normaxes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
            final_step = max(int(row["step"]) for row in rows)
            final = [row for row in rows if int(row["step"]) == final_step]
            normaxes[0].plot([int(r["layer"]) + 1 for r in final], [float(r["nonlinear_linear_rms_ratio"]) for r in final], marker="o")
            normaxes[0].set(xlabel="Layer", ylabel="Nonlinear / linear activation RMS", title=f"Step {final_step}")
            for layer in sorted({int(r["layer"]) for r in rows}):
                subset = [r for r in rows if int(r["layer"]) == layer]
                normaxes[1].plot([int(r["step"]) for r in subset], [float(r["nonlinear_linear_rms_ratio"]) for r in subset], label=str(layer + 1))
            normaxes[1].set(xlabel="Optimizer step", ylabel="Nonlinear / linear activation RMS")
            normaxes[1].legend(title="Layer", ncol=2, fontsize=7)
            normfig.suptitle(f"{args['size']} / {label}")
            normfig.savefig(run / "norm_ratios.png", dpi=160)
            plt.close(normfig)
    for axis, size in zip(axes, ("small", "base")):
        axis.set(title=size, xlabel="Training tokens (millions)", ylabel="Validation cross entropy")
        if axis.lines:
            axis.legend(fontsize=8)
    fig.savefig(root / "validation_loss.png", dpi=160)
    plt.close(fig)
    if summary:
        with (root / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    summarize(sys.argv[1])
