import contextlib
import math

import torch
import torch.nn.functional as F


class QueryDiagnostics:
    def __init__(self, model):
        self.model = model
        self.sums = {}
        self.handles = []

    def __enter__(self):
        for index, block in enumerate(self.model.transformer.h):
            self.handles.append(block.attn.register_forward_pre_hook(self._hook(index)))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()

    def _hook(self, index):
        @torch.no_grad()
        def collect(attn, inputs):
            x = inputs[0]
            d = attn.n_embd
            if attn.config.query_mode in ("identity", "residual_gelu"):
                linear = x
            else:
                bias = attn.c_attn.bias[:d] if attn.c_attn.bias is not None else None
                linear = F.linear(x, attn.c_attn.weight[:d], bias)
            raw_linear = linear.float()
            if hasattr(attn, "identity_scale"):
                linear = linear * attn.identity_scale
            if hasattr(attn, "query_layernorm_output"):
                linear = attn.query_layernorm_output(linear)
            if hasattr(attn, "residual_in"):
                nonlinear = attn.residual_layernorm_output(attn.residual_out(
                    F.gelu(attn.residual_in(attn.residual_rmsnorm_input(x)))))
            else:
                nonlinear = torch.zeros_like(linear)
            linear, nonlinear = linear.float(), nonlinear.float()
            values = torch.stack((linear.square().sum(), nonlinear.square().sum(),
                                  (linear * nonlinear).sum(),
                                  linear.new_tensor(linear.numel()), raw_linear.square().sum())).double()
            self.sums[index] = self.sums.get(index, torch.zeros_like(values)) + values
        return collect

    def rows(self, step):
        rows = []
        for index, values in self.sums.items():
            attn = self.model.transformer.h[index].attn
            lin2, nonlin2, dot, count, raw_lin2 = values.cpu().tolist()
            row = dict(step=step, layer=index, linear_rms=math.sqrt(lin2 / count),
                       raw_linear_rms=math.sqrt(raw_lin2 / count),
                       nonlinear_rms=math.sqrt(nonlin2 / count),
                       nonlinear_linear_rms_ratio=math.sqrt(nonlin2 / max(lin2, 1e-30)),
                       cosine=dot / max(math.sqrt(lin2 * nonlin2), 1e-30))
            if attn.config.query_mode not in ("identity", "residual_gelu"):
                row["wq_frobenius"] = attn.c_attn.weight[:attn.n_embd].float().norm().item()
            else:
                row["wq_frobenius"] = None
            for name in ("residual_in", "residual_out", "residual_layernorm_output", "query_layernorm_output"):
                row[name + "_weight_frobenius"] = (
                    getattr(attn, name).weight.float().norm().item() if hasattr(attn, name) else None)
            if hasattr(attn, "identity_scale"):
                scale = attn.identity_scale.detach().float()
                row.update(identity_scale_l2=scale.norm().item(),
                           identity_scale_mean=scale.mean().item(),
                           identity_scale_min=scale.min().item(),
                           identity_scale_max=scale.max().item())
            rows.append(row)
        return rows


@contextlib.contextmanager
def nonlinear_multiplier(model, alpha):
    handles = []
    try:
        for block in model.transformer.h:
            if hasattr(block.attn, "residual_layernorm_output"):
                handles.append(block.attn.residual_layernorm_output.register_forward_hook(
                    lambda module, inputs, output: output * alpha))
        yield
    finally:
        for handle in handles:
            handle.remove()
