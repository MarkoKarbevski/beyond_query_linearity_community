"""Measure the change in next-token loss from removing f(X) in one attention layer."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig


def matched_linear(linear, nonlinear, heads):
    a = linear.unflatten(-1, (heads, -1))
    q = (linear + nonlinear).unflatten(-1, (heads, -1))
    norm = a.norm(dim=-1, keepdim=True)
    if (norm == 0).any():
        raise ValueError('A zero linear head has no direction to rescale')
    return (a * (q.norm(dim=-1, keepdim=True) / norm)).flatten(-2)


def intervene(attn, condition):
    handles = []
    linear = []
    if condition == 'matched':
        def identity(module, inputs):
            x = inputs[0]
            linear.append(x * module.identity_scale if hasattr(module, 'identity_scale') else x)

        def projection(module, inputs, output):
            linear.append(output[..., :attn.n_embd])

        if attn.config.query_mode == 'residual_gelu':
            handles.append(attn.register_forward_pre_hook(identity))
        elif attn.config.query_mode == 'linear_plus_nonlinear':
            handles.append(getattr(attn, 'query_layernorm_output', attn.c_attn).register_forward_hook(projection))
        else:
            raise ValueError('No supported nonlinear query')

    def replace(module, inputs, output):
        if condition == 'zero':
            return torch.zeros_like(output)
        a = linear.pop()
        return matched_linear(a, output, attn.num_heads) - a

    handles.append(attn.residual_layernorm_output.register_forward_hook(replace))
    return handles


def losses(model, hidden, targets):
    x = model.transformer.ln_f(hidden)
    pieces = []
    for chunk, labels in zip(x.split(128, dim=1), targets.split(128, dim=1)):
        logits = model.lm_head(chunk)
        pieces.append(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction='none').view_as(labels))
    return torch.cat(pieces, 1).double().mean(1)


@torch.inference_mode()
def run(manifest, output, threads):
    started = time.monotonic()
    torch.set_num_threads(threads)
    meta = json.loads(manifest.read_text())
    name = manifest.parent.name
    state = torch.load(meta['checkpoint'], map_location='cpu', mmap=True, weights_only=False)
    cfg = GPTConfig(**state['metadata']['model'])
    assert state['step'] == 20000 == meta['checkpoint_step']
    assert cfg.query_mode == meta['mode'] and state['metadata']['args']['size'] == meta['size']
    with torch.device('meta'):
        model = GPT(cfg)
    model.load_state_dict(state['model'], strict=True, assign=True)
    model.eval()
    del state
    data = np.memmap(meta['data'], dtype='<u2', mode='r')
    sequences = []
    for sample in meta['samples']:
        start = sample['token_offset']
        block = data[start:start + sample['tokens'] + 1]
        assert hashlib.sha256(block[:-1].tobytes()).hexdigest() == sample['token_sha256']
        sequences.append(block)
    tokens = torch.from_numpy(np.stack(sequences).astype(np.int64))
    x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
    tr = model.transformer
    hidden = tr.drop(tr.wte(x) + tr.wpe(torch.arange(x.size(1))))
    prefixes = []
    for block in tr.h:
        prefixes.append(hidden)
        hidden = block(hidden)
    baseline = losses(model, hidden, y)
    reference = model(x[:1], y[:1])[1]
    torch.testing.assert_close(baseline[0].float(), reference, rtol=1e-5, atol=1e-5)
    result = dict(model=name, checkpoint=meta['checkpoint'], step=meta['checkpoint_step'],
                  inputs=meta['samples'], seed=meta['sample_seed'], device='CPU float32',
                  baseline=baseline.tolist(), conditions={})
    output.mkdir(parents=True, exist_ok=True)
    for condition in ('zero', 'matched'):
        rows = []
        for i, block in enumerate(tr.h):
            handles = intervene(block.attn, condition)
            try:
                changed = block(prefixes[i])
            finally:
                for handle in handles:
                    handle.remove()
            for j in range(i + 1, len(tr.h)):
                changed = tr.h[j](changed)
            score = losses(model, changed, y)
            assert torch.isfinite(score).all()
            delta = score - baseline
            rows.append(dict(layer=i + 1, losses=score.tolist(), deltas=delta.tolist(),
                             mean_delta=delta.mean().item(), sequences_worse=int((delta > 0).sum())))
            print(name, condition, i+1, round(delta.mean().item(), 6), round(time.monotonic()-started, 1), flush=True)
        result['conditions'][condition] = rows
        (output / (name + '.json')).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(args.manifest, args.output, args.threads)
