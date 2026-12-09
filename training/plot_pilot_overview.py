import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    colors = {"original": "#707070", "residual_gelu": "#D55E00", "linear_plus_nonlinear": "#0072B2"}
    labels = {"original": "Linear", "residual_gelu": "Identity + nonlinear", "linear_plus_nonlinear": "Learned Wq + nonlinear"}
    size_colors = {"small": "#0072B2", "base": "#D55E00"}
    size_labels = {"small": "Small: 6 layers", "base": "Base: 12 layers"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.14, top=0.86, hspace=0.48, wspace=0.29)
    for column, size in enumerate(("small", "base")):
        axis = axes[0, column]
        for mode in ("original", "residual_gelu", "linear_plus_nonlinear"):
            folder = root / f"{size}_{mode}"
            points = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            points = [p for p in points if p["event"] == "validation" and p["tokens"] >= 20_000_000]
            axis.plot([p["tokens"] / 1e6 for p in points], [p["loss"] for p in points],
                      color=colors[mode], linewidth=2,
                      label=f"{labels[mode]}: {points[-1]['loss']:.4f}")
        axis.set(title=f"{size.capitalize()} model: validation loss", xlabel="Training tokens (millions)",
                 ylabel="Cross entropy (lower is better)")
        axis.legend(frameon=False, fontsize=8.5)
        axis.grid(axis="y", color="#e8e8e8", linewidth=0.7)
        folder = root / f"{size}_linear_plus_nonlinear"
        with (folder / "query_norms.csv").open() as handle:
            norms = list(csv.DictReader(handle))
        last = max(int(row["step"]) for row in norms)
        norms = [row for row in norms if int(row["step"]) == last]
        axes[1, 0].plot([int(row["layer"]) + 1 for row in norms],
                        [float(row["nonlinear_linear_rms_ratio"]) for row in norms],
                        marker="o", markersize=4, linewidth=2, color=size_colors[size], label=size_labels[size])
        result = json.loads((folder / "result.json").read_text())
        full_loss = next(a["validation_loss"] for a in result["ablations"] if a["alpha"] == 1)
        axes[1, 1].plot([a["alpha"] for a in result["ablations"]],
                        [a["validation_loss"] - full_loss for a in result["ablations"]],
                        marker="o", linewidth=2, color=size_colors[size], label=size_labels[size])
    axes[1, 0].axhline(1, color="#aaa", linestyle="--", linewidth=1)
    axes[1, 0].set(title="Final nonlinear / linear contribution", xlabel="Layer (one-based)",
                   ylabel="RMS[f(X)] / RMS[X Wq]")
    axes[1, 1].set(title="Loss increase when reducing the nonlinear branch", xlabel="Nonlinear multiplier (attention scale fixed)",
                   ylabel="Change in validation cross entropy", xticks=[0, 0.25, 0.5, 0.75, 1])
    for axis in axes[1]:
        axis.legend(frameon=False, fontsize=9)
        axis.grid(axis="y", color="#e8e8e8", linewidth=0.7)
    fig.suptitle("Learnable Wq + nonlinear queries", fontsize=18, y=0.96)
    fig.text(0.5, 0.905, "Two-size OpenWebText pilot | seed 42 | 100M training tokens per run", ha="center", fontsize=11)
    fig.text(0.5, 0.045, "Baseline sizes: 45.2M and 124.4M parameters; new mode: 46.7M and 131.5M.\n"
             "Single-seed pilot, unequal parameter counts. Ablations also change attention logits; they do not prove nonlinearity is necessary.",
             ha="center", fontsize=9, color="#555")
    fig.savefig(root / "pilot_overview.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    plot(parser.parse_args().results)
