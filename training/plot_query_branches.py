import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def render(folder):
    folder = Path(folder)
    meta = json.loads((folder / 'analysis.json').read_text())
    arrays = np.load(folder / 'branch_samples.npz')
    samples = arrays['samples']
    scales = np.load(folder / 'scale_vectors.npz')
    layers = samples.shape[1]
    branch = meta['branch_name']
    title = f"{meta['size'].capitalize()} · {branch} + f(X) · step {meta['checkpoint_step']:,}"
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    colors = ('#176ba0', '#c66d1c')

    def grid(heading):
        rows = math.ceil(layers / 3)
        height = rows * 2.8 + 1.7
        fig, axes = plt.subplots(rows, 3, figsize=(13, height), squeeze=False)
        fig.suptitle(heading, x=.06, y=1 - .15 / height, ha='left', va='top', fontsize=16, fontweight='bold')
        fig.text(.06, 1 - .62 / height, title, va='top', color='#53616e')
        for ax in axes.flat[layers:]:
            ax.set_visible(False)
        for i, ax in enumerate(axes.flat[:layers]):
            ax.set_title(f'Layer {i + 1}', loc='left', fontsize=10)
            ax.grid(axis='y', alpha=.15)
        fig.subplots_adjust(left=.06, right=.98, top=1 - 1.15 / height,
                            bottom=.8 / height, hspace=.65, wspace=.3)
        return fig, list(axes.flat[:layers])

    def histogram(ax, values, bins, **kwargs):
        valid = values[np.isfinite(values)]
        ax.hist(valid, bins=bins, weights=np.full(len(valid), 100 / max(len(valid), 1)),
                histtype='step', linewidth=1.7, **kwargs)

    fig, axes = grid('Relative branch magnitude · token histograms')
    for layer, ax in enumerate(axes):
        share = samples[:, layer, :, 2].ravel()
        histogram(ax, share, np.linspace(0, 1, 41), color=colors[0])
        ax.axvline(.5, color='#7f8790', linestyle='--', linewidth=.9)
        ax.set(xlim=(0, 1), xlabel='||linear|| / (||linear|| + ||f(X)||)', ylabel='Tokens (%)')
        ax.text(.97, .92, f'median {np.nanmedian(share):.3f}', transform=ax.transAxes, ha='right', va='top', fontsize=9)
    fig.text(.06, .02, f"{meta['sequences']} validation sequences × {meta['sequence_length']} tokens. L2 across features; dashed line = equal norms. CPU FP32.", fontsize=9)
    fig.savefig(folder / 'relative_share_histograms.png', dpi=150)
    plt.close(fig)

    fig, axes = grid('Branch output norms · token histograms')
    for layer, ax in enumerate(axes):
        a, b = samples[:, layer, :, 0].ravel(), samples[:, layer, :, 1].ravel()
        bins = np.linspace(0, max(a.max(), b.max()) * 1.001, 41)
        histogram(ax, a, bins, color=colors[0], label=branch)
        histogram(ax, b, bins, color=colors[1], label='f(X), after output LayerNorm')
        ax.set(xlabel='Per-token L2 norm', ylabel='Tokens (%)')
    axes[0].legend(fontsize=7, frameon=False, loc='upper left')
    fig.text(.06, .02, 'Both branches are measured before the fixed /2. Norm axes vary by layer; each panel includes the full range.', fontsize=9)
    fig.savefig(folder / 'branch_norm_histograms.png', dpi=150)
    plt.close(fig)

    fig, axes = grid('Absolute learned scale values · by feature and layer')
    output = np.abs(scales['f_output_scale'])
    identity = np.abs(scales['identity_scale']) if 'identity_scale' in scales else None
    maximum = max(output.max(), identity.max() if identity is not None else 0) * 1.05
    bins = np.linspace(0, maximum, 41)
    for layer, ax in enumerate(axes):
        histogram(ax, output[layer], bins, color=colors[1], label='|output LayerNorm scale|')
        if identity is not None:
            if meta['learned_identity_scale']:
                histogram(ax, identity[layer], bins, color=colors[0], label='|s|, learned')
            else:
                ax.axvline(1, color=colors[0], linestyle='--', linewidth=1.5, label='|s| = 1, fixed')
        ax.set(xlim=(0, maximum), xlabel='Absolute scale value', ylabel='Features (%)')
    axes[0].legend(fontsize=7, frameon=False)
    note = 'Output normalization is LayerNorm. RMSNorm is used at the nonlinear branch input.'
    if identity is None:
        note += ' This Wq model has no identity scale vector.'
    elif not meta['learned_identity_scale']:
        note += ' Fixed s = 1 is a reference, not a learned distribution.'
    fig.text(.06, .02, note, fontsize=8.5)
    fig.savefig(folder / 'scale_magnitude_histograms.png', dpi=150)
    plt.close(fig)

    a = np.sqrt(np.square(samples[..., 0].astype(np.float64)).sum(axis=2))
    b = np.sqrt(np.square(samples[..., 1].astype(np.float64)).sum(axis=2))
    share = np.divide(a, a + b, out=np.full_like(a, np.nan), where=a + b > 0)
    fig, ax = plt.subplots(figsize=(11, 6))
    picture = ax.imshow(share, vmin=0, vmax=1, cmap='cividis', aspect='auto')
    ax.set(xticks=range(layers), xticklabels=range(1, layers + 1),
           yticks=range(len(share)), yticklabels=[f'Sequence {i + 1}' for i in range(len(share))],
           xlabel='Attention layer', title='Relative branch magnitude for each text sequence')
    for i in range(len(share)):
        for j in range(layers):
            ax.text(j, i, f'{share[i, j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if share[i, j] < .55 else 'black')
    fig.colorbar(picture, ax=ax, label='||linear||F / (||linear||F + ||f(X)||F)')
    fig.suptitle(title, fontsize=12)
    fig.text(.08, .02, 'Frobenius norms over the whole sequence; different from averaging per-token ratios. Sample offsets are in sequence_norms.csv.', fontsize=8)
    fig.subplots_adjust(left=.13, right=.97, bottom=.12, top=.86)
    fig.savefig(folder / 'sequence_shares.png', dpi=150)
    plt.close(fig)

    with (folder / 'layer_summary.csv').open() as f:
        rows = list(csv.DictReader(f))
    lines = [f'# {title}', '',
             f"Samples: {meta['sequences']} fixed validation sequences, {meta['sequence_length']} tokens each, seed {meta['sample_seed']}. CPU FP32 inference on an unchanged trained checkpoint.", '',
             f"Linear branch: **{branch}**. f(X) is measured after its learned output **LayerNorm**. The nonlinear input uses RMSNorm.", '',
             'X is the attention input after the block input LayerNorm. Its shared affine scale is not the extra identity-only s vector; both are labelled separately in the raw scale data.', '',
             'Token histograms use L2 norms across embedding features. Sequence plots use Frobenius norms across tokens and features. The common /2 cancels from the requested ratio.', '',
             '**A larger branch norm does not establish better predictions.** The denominator is the sum of branch norms, not the norm of their sum; alignment and cancellation also matter. Token samples are correlated, so this is descriptive analysis, not a significance test.', '',
             '| Layer | Mean linear L2 | Mean f(X) L2 | Share median | Share 5–95% | Tokens with linear norm > nonlinear |',
             '|---:|---:|---:|---:|---|---:|']
    for r in rows:
        lines.append(f"| {r['layer']} | {float(r['linear_l2_mean']):.3f} | {float(r['nonlinear_l2_mean']):.3f} | {float(r['share_median']):.3f} | {float(r['share_q05']):.3f}–{float(r['share_q95']):.3f} | {100 * float(r['fraction_linear_larger']):.1f}% |")
    for filename in ['relative_share_histograms', 'branch_norm_histograms', 'scale_magnitude_histograms', 'sequence_shares']:
        lines += ['', f'![{filename.replace("_", " ")}]({filename}.png)']
    lines += ['', 'Raw data: [per-layer summary](layer_summary.csv), [per-sequence norms](sequence_norms.csv), '
              '[all signed and absolute scale values](scale_values.csv), [provenance and sample offsets](analysis.json).', '',
              '`branch_samples.npz` has shape [sequence, layer, token, metric], with metrics linear L2, nonlinear L2, relative share, and cosine alignment. '
              '`scale_vectors.npz` contains the full scale vectors. No training state is modified.', '']
    (folder / 'report.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    render(sys.argv[1])
