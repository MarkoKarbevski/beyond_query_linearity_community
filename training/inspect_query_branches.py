import argparse
import csv
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig


def branch_statistics(linear, nonlinear):
    linear, nonlinear = linear.float(), nonlinear.float()
    a = torch.linalg.vector_norm(linear, dim=-1)
    b = torch.linalg.vector_norm(nonlinear, dim=-1)
    share = torch.where(a + b > 0, a / (a + b), torch.nan)
    cosine = torch.where(a * b > 0, (linear * nonlinear).sum(-1) / (a * b), torch.nan)
    return torch.stack((a, b, share, cosine), dim=-1).detach().cpu().numpy()


class BranchCapture:
    def __init__(self, model):
        self.model, self.handles, self.linear, self.samples = model, [], {}, {}

    def __enter__(self):
        for index, block in enumerate(self.model.transformer.h):
            attn = block.attn
            if not hasattr(attn, 'residual_layernorm_output'):
                raise ValueError('A nonlinear query branch is required')
            if attn.config.query_mode == 'residual_gelu':
                self.handles.append(attn.register_forward_pre_hook(self.identity_hook(index)))
            elif attn.config.query_mode == 'linear_plus_nonlinear':
                self.handles.append(attn.c_attn.register_forward_hook(self.query_hook(index, attn.n_embd)))
                if hasattr(attn, 'query_layernorm_output'):
                    self.handles.append(attn.query_layernorm_output.register_forward_hook(self.query_hook(index)))
            else:
                raise ValueError('Unsupported query mode')
            self.handles.append(attn.residual_layernorm_output.register_forward_hook(self.nonlinear_hook(index)))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def identity_hook(self, index):
        def capture(attn, inputs):
            x = inputs[0]
            self.linear[index] = x * attn.identity_scale if hasattr(attn, 'identity_scale') else x
        return capture

    def query_hook(self, index, width=None):
        def capture(module, inputs, output):
            self.linear[index] = output[..., :width] if width is not None else output
        return capture

    def nonlinear_hook(self, index):
        def capture(module, inputs, output):
            self.samples[index] = branch_statistics(self.linear.pop(index), output)
        return capture

    def batch(self):
        result = np.stack([self.samples[i] for i in range(self.model.config.n_layer)], axis=1)
        self.samples.clear()
        return result


def sample_sequences(path, length, count, seed):
    data = np.memmap(path, dtype='<u2', mode='r')
    blocks = (len(data) - 1) // length
    if not 0 < count <= blocks:
        raise ValueError('Requested sample count exceeds available complete blocks')
    starts = np.random.default_rng(seed).permutation(blocks)[:count] * length
    tokens = np.stack([data[start:start + length] for start in starts]).astype(np.int64)
    return tokens, starts


def sequence_statistics(samples):
    a = np.sqrt(np.square(samples[..., 0].astype(np.float64)).sum(axis=2))
    b = np.sqrt(np.square(samples[..., 1].astype(np.float64)).sum(axis=2))
    return a, b, np.divide(a, a + b, out=np.full_like(a, np.nan), where=a + b > 0)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect(args):
    if args.output.exists():
        raise FileExistsError(f'Use a fresh analysis directory: {args.output}')
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = GPTConfig(**checkpoint['metadata']['model'])
    if checkpoint['step'] != args.require_step:
        raise ValueError(f"Expected step {args.require_step}, got {checkpoint['step']}")
    if cfg.query_mode not in ('residual_gelu', 'linear_plus_nonlinear'):
        raise ValueError('Checkpoint has no supported nonlinear query branch')
    length = args.sequence_length or cfg.block_size
    if not 0 < length <= cfg.block_size:
        raise ValueError('Sequence length must fit the checkpoint context')
    with torch.device('meta'):
        model = GPT(cfg)
    model.load_state_dict(checkpoint['model'], strict=True, assign=True)
    model.eval()
    metadata = checkpoint['metadata']
    checkpoint_step = checkpoint['step']
    del checkpoint
    tokens, starts = sample_sequences(args.data, length, args.sequences, args.seed)
    if tokens.max() >= cfg.vocab_size:
        raise ValueError('Token IDs exceed checkpoint vocabulary')
    records = []
    with torch.inference_mode(), BranchCapture(model) as monitor:
        for first in range(0, len(tokens), args.batch_size):
            model(torch.from_numpy(tokens[first:first + args.batch_size]))
            records.append(monitor.batch())
            print(f'{args.output.name}: sampled {min(first + args.batch_size, len(tokens))}/{len(tokens)} sequences', flush=True)
    samples = np.concatenate(records, axis=0)
    learned = bool(cfg.learnable_identity_scale)
    identity = cfg.query_mode == 'residual_gelu'
    branch_name = ('s * X (learned)' if learned else 'X (fixed s = 1)') if identity else 'WqX'
    if getattr(cfg, 'linear_query_norm', 'none') == 'layernorm':
        branch_name = 'LayerNorm(WqX)'
    scales = {'f_output_scale': np.stack([b.attn.residual_layernorm_output.weight.detach().numpy() for b in model.transformer.h]),
              'attention_input_layernorm_scale': np.stack([b.ln_1.weight.detach().numpy() for b in model.transformer.h]),
              'f_input_rmsnorm_scale': np.stack([b.attn.residual_rmsnorm_input.weight.detach().numpy() for b in model.transformer.h])}
    if identity:
        scales['identity_scale'] = np.stack([b.attn.identity_scale.detach().numpy() if learned else np.ones(cfg.n_embd, dtype=np.float32)
                                             for b in model.transformer.h])
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / 'branch_samples.npz', samples=samples, sequence_offsets=starts)
    np.savez_compressed(args.output / 'scale_vectors.npz', **scales)
    sequence_a, sequence_b, sequence_share = sequence_statistics(samples)
    sequence_rows, layer_rows, scale_rows = [], [], []
    for layer in range(cfg.n_layer):
        layer_data = samples[:, layer].reshape(-1, 4)
        valid = layer_data[:, 2][np.isfinite(layer_data[:, 2])]
        row = dict(layer=layer + 1, linear_l2_mean=float(layer_data[:, 0].mean()),
                   nonlinear_l2_mean=float(layer_data[:, 1].mean()),
                   share_mean=float(valid.mean()), share_q05=float(np.quantile(valid, .05)),
                   share_median=float(np.median(valid)), share_q95=float(np.quantile(valid, .95)),
                   fraction_linear_larger=float((valid > .5).mean()),
                   undefined_share_count=int(len(layer_data) - len(valid)),
                   cosine_mean=float(np.nanmean(layer_data[:, 3])))
        layer_rows.append(row)
        for sequence in range(len(tokens)):
            sequence_rows.append(dict(sequence=sequence + 1, token_offset=int(starts[sequence]), layer=layer + 1,
                                      linear_frobenius=float(sequence_a[sequence, layer]),
                                      nonlinear_frobenius=float(sequence_b[sequence, layer]),
                                      sequence_share=float(sequence_share[sequence, layer]),
                                      mean_token_share=float(np.nanmean(samples[sequence, layer, :, 2]))))
        for name, vectors in scales.items():
            for feature, value in enumerate(vectors[layer]):
                scale_rows.append(dict(layer=layer + 1, scale=name, feature=feature, value=float(value), absolute_value=abs(float(value))))
    write_csv(args.output / 'layer_summary.csv', layer_rows)
    write_csv(args.output / 'sequence_norms.csv', sequence_rows)
    write_csv(args.output / 'scale_values.csv', scale_rows)
    sample_info = [dict(sequence=i + 1, token_offset=int(start), tokens=length,
                        token_sha256=hashlib.sha256(tokens[i].astype('<u2').tobytes()).hexdigest())
                   for i, start in enumerate(starts)]
    manifest = dict(status='complete', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    checkpoint=str(args.checkpoint.resolve()), checkpoint_step=checkpoint_step,
                    checkpoint_source_commit=metadata['git_commit'],
                    analysis_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    analysis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    size=metadata['args']['size'], mode=cfg.query_mode, branch_name=branch_name,
                    learned_identity_scale=learned, output_norm='LayerNorm', input_norm='RMSNorm',
                    precision='CPU float32 inference; training checkpoints were BF16 autocast', torch=str(torch.__version__),
                    sequences=args.sequences, sequence_length=length, layers=cfg.n_layer, width=cfg.n_embd,
                    sample_seed=args.seed, samples=sample_info, data=str(args.data.resolve()),
                    x_definition='X is the attention input after the block input LayerNorm; its shared affine scale is distinct from the extra identity-only s vector.',
                    data_manifest=metadata.get('data'),
                    norm_definition='Per-token L2 over embedding features, measured before the shared fixed /2. Sequence norm is Frobenius over tokens and features.',
                    share_definition='linear_l2 / (linear_l2 + nonlinear_l2); NaN for zero/zero; not a fraction of the combined query norm.',
                    scale_definition='Absolute feature weights of identity_scale (if present) and residual_layernorm_output.weight. Fixed identity is labelled s=1.',
                    caution='Magnitude and scale weights do not establish which branch improves prediction; attribution requires controlled ablations.')
    (args.output / 'analysis.json').write_text(json.dumps(manifest, indent=2) + '\n')
    from plot_query_branches import render
    render(args.output)
    print(json.dumps(dict(status='complete', output=str(args.output), branch=branch_name)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sequences', type=int, default=16)
    parser.add_argument('--sequence-length', type=int)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--require-step', type=int, default=20000)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error('Batch size and threads must be positive')
    inspect(args)
