import io
import json
import math
import sys
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CausalSelfAttention, GPT, GPTConfig
from query_diagnostics import QueryDiagnostics, nonlinear_multiplier
from run_query_pilot import matched_initialization


def config(mode):
    return GPTConfig(n_layer=2, n_embd=32, num_heads=4, head_size=8,
                     mlp_hidden_size=128, vocab_size=128, block_size=16,
                     query_mode=mode, scale=(0.5 if mode in ("residual_gelu", "linear_plus_nonlinear") else 1) / math.sqrt(8))


class QueryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    def test_explicit_formula_and_gradients(self):
        attention = CausalSelfAttention(config("linear_plus_nonlinear"))
        self.assertEqual(tuple(attention.c_attn.weight.shape), (96, 32))
        x = torch.randn(2, 7, 32, requires_grad=True)
        q, k, v = attention.c_attn(x).split(32, dim=-1)
        f = attention.residual_layernorm_output(attention.residual_out(
            F.gelu(attention.residual_in(attention.residual_rmsnorm_input(x)))))
        q = (q + f) * 0.5
        q, k, v = [value.view(2, 7, 4, 8).transpose(1, 2) for value in (q, k, v)]
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        expected = attention.c_proj(expected.transpose(1, 2).contiguous().view(2, 7, 32))
        actual = attention(x)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        for grad in (attention.c_attn.weight.grad[:32], attention.residual_in.weight.grad,
                     attention.residual_out.weight.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

    def test_manual_attention_matches_sdpa(self):
        attention = CausalSelfAttention(config("linear_plus_nonlinear"))
        x = torch.randn(2, 7, 32)
        expected = attention(x)
        attention.register_buffer("bias", torch.ones(16, 16).tril().view(1, 1, 16, 16))
        attention.flash = False
        torch.testing.assert_close(attention(x), expected, atol=1e-6, rtol=1e-5)

    def test_legacy_modes_match_notebook(self):
        notebook = Path(__file__).resolve().parents[1] / "notebooks" / "beyondlinearity_V3 (1).ipynb"
        source = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][2]["source"])
        legacy = types.ModuleType("legacy_query_model")
        sys.modules[legacy.__name__] = legacy
        exec(compile(source, str(notebook), "exec"), legacy.__dict__)
        for mode in ("original", "identity", "residual", "residual_gelu"):
            with self.subTest(mode=mode):
                old = legacy.CausalSelfAttention(config(mode)).eval()
                new = CausalSelfAttention(config(mode)).eval()
                new.load_state_dict(old.state_dict(), strict=True)
                x = torch.randn(2, 7, 32)
                torch.testing.assert_close(new(x), old(x), atol=0, rtol=0)

    def test_shared_initialization(self):
        models = {mode: GPT(config(mode)) for mode in ("original", "residual_gelu", "linear_plus_nonlinear")}
        for model in models.values():
            matched_initialization(model, 42)
        original = dict(models["original"].named_parameters())
        for mode, model in models.items():
            for name, value in model.named_parameters():
                if name in original and "c_attn" not in name:
                    torch.testing.assert_close(value, original[name], atol=0, rtol=0)
            for index in range(2):
                weight = model.transformer.h[index].attn.c_attn.weight
                baseline = models["original"].transformer.h[index].attn.c_attn.weight
                torch.testing.assert_close(weight[-64:], baseline[-64:], atol=0, rtol=0)
        for index in range(2):
            a = models["linear_plus_nonlinear"].transformer.h[index].attn
            b = models["residual_gelu"].transformer.h[index].attn
            torch.testing.assert_close(a.residual_in.weight, b.residual_in.weight, atol=0, rtol=0)

    def test_diagnostics_ablation_and_checkpoint(self):
        model = GPT(config("linear_plus_nonlinear")).eval()
        tokens = torch.randint(128, (2, 7))
        expected = model(tokens, tokens)[0]
        with torch.no_grad(), QueryDiagnostics(model) as monitor:
            actual = model(tokens, tokens)[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        rows = monitor.rows(0)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertGreater(row["linear_rms"], 0)
            self.assertGreater(row["nonlinear_rms"], 0)
            self.assertAlmostEqual(row["nonlinear_linear_rms_ratio"], row["nonlinear_rms"] / row["linear_rms"])
        with nonlinear_multiplier(model, 0):
            ablated = model(tokens, tokens)[0]
        self.assertFalse(torch.allclose(ablated, expected))
        torch.testing.assert_close(model(tokens, tokens)[0], expected, atol=0, rtol=0)
        stream = io.BytesIO()
        torch.save(model.state_dict(), stream)
        stream.seek(0)
        restored = GPT(config("linear_plus_nonlinear")).eval()
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        torch.testing.assert_close(restored(tokens, tokens)[0], expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
