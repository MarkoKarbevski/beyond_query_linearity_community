import io
import unittest

import torch
import torch.nn.functional as F

from model import CausalSelfAttention, GPT
from query_diagnostics import QueryDiagnostics
from run_query_pilot import make_config, matched_initialization
from test_query_modes import config


class NormalizedQueryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_formula_scaling_and_gradients_for_both_modes(self):
        for mode in ("original", "linear_plus_nonlinear"):
            with self.subTest(mode=mode):
                cfg = config(mode)
                cfg.linear_query_norm = "layernorm"
                attention = CausalSelfAttention(cfg)
                x = torch.randn(2, 7, 32)
                raw_q, k, v = attention.c_attn(x).split(32, dim=-1)
                q = F.layer_norm(raw_q, (32,), attention.query_layernorm_output.weight, None, 1e-5)
                if mode == "linear_plus_nonlinear":
                    nonlinear = attention.residual_layernorm_output(attention.residual_out(
                        F.gelu(attention.residual_in(attention.residual_rmsnorm_input(x)))))
                    q = (q + nonlinear) / 2
                q, k, v = [t.view(2, 7, 4, 8).transpose(1, 2) for t in (q, k, v)]
                expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                expected = attention.c_proj(expected.transpose(1, 2).contiguous().view(2, 7, 32))
                actual = attention(x)
                torch.testing.assert_close(actual, expected)
                actual.square().mean().backward()
                grads = [attention.c_attn.weight.grad[:32], attention.query_layernorm_output.weight.grad]
                if mode == "linear_plus_nonlinear":
                    grads += [attention.residual_in.weight.grad, attention.residual_out.weight.grad]
                for grad in grads:
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.norm().item(), 0)
                attention.register_buffer("bias", torch.ones(16, 16).tril().view(1, 1, 16, 16))
                attention.flash = False
                torch.testing.assert_close(attention(x), actual.detach(), rtol=1e-5, atol=1e-6)

    def test_diagnostics_measure_pre_and_post_norm(self):
        for mode in ("original", "linear_plus_nonlinear"):
            cfg = config(mode)
            cfg.linear_query_norm = "layernorm"
            model = GPT(cfg).eval()
            tokens = torch.randint(128, (2, 7))
            with torch.no_grad():
                x = model.transformer.wte(tokens) + model.transformer.wpe(torch.arange(7))
                x = model.transformer.h[0].ln_1(x)
                attention = model.transformer.h[0].attn
                raw = F.linear(x, attention.c_attn.weight[:32])
                normalized = attention.query_layernorm_output(raw)
                expected = model(tokens, tokens)[0]
                with QueryDiagnostics(model) as monitor:
                    actual = model(tokens, tokens)[0]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            row = monitor.rows(0)[0]
            self.assertAlmostEqual(row["raw_linear_rms"], raw.square().mean().sqrt().item(), places=6)
            self.assertAlmostEqual(row["linear_rms"], normalized.square().mean().sqrt().item(), places=6)
            self.assertGreater(row["query_layernorm_output_weight_frobenius"], 0)
            self.assertAlmostEqual(row["nonlinear_linear_rms_ratio"], row["nonlinear_rms"] / row["linear_rms"])

    def test_shared_parameters_and_checkpoint_round_trip(self):
        plain_cfg = config("linear_plus_nonlinear")
        normalized_cfg = config("linear_plus_nonlinear")
        normalized_cfg.linear_query_norm = "layernorm"
        plain, normalized = GPT(plain_cfg), GPT(normalized_cfg)
        for model in (plain, normalized):
            matched_initialization(model, 42)
        reference = dict(plain.named_parameters())
        for name, parameter in normalized.named_parameters():
            if name in reference:
                torch.testing.assert_close(parameter, reference[name], atol=0, rtol=0)
        extra = sum(p.numel() for p in normalized.parameters()) - sum(p.numel() for p in plain.parameters())
        self.assertEqual(extra, normalized_cfg.n_layer * normalized_cfg.n_embd)
        stream = io.BytesIO()
        torch.save(normalized.state_dict(), stream)
        stream.seek(0)
        restored = GPT(normalized_cfg)
        restored.load_state_dict(torch.load(stream, weights_only=True), strict=True)
        tokens = torch.randint(128, (2, 7))
        torch.testing.assert_close(restored(tokens, tokens)[0], normalized(tokens, tokens)[0], atol=0, rtol=0)

    def test_rejects_undefined_normalization_and_identity_modes(self):
        for mode, norm in (("original", "unknown"), ("identity", "layernorm"), ("residual_gelu", "layernorm")):
            cfg = config(mode)
            cfg.linear_query_norm = norm
            with self.assertRaises(ValueError):
                CausalSelfAttention(cfg)
        self.assertEqual(make_config("base", "original", linear_query_norm="layernorm").scale, 0.125)
        self.assertEqual(make_config("base", "linear_plus_nonlinear", linear_query_norm="layernorm").scale, 0.0625)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_bfloat16_gpu_training_step(self):
        for mode in ("original", "linear_plus_nonlinear"):
            cfg = config(mode)
            cfg.linear_query_norm = "layernorm"
            model = GPT(cfg).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
            tokens = torch.randint(128, (2, 7), device="cuda")
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(tokens, tokens)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()


if __name__ == "__main__":
    unittest.main(verbosity=2)
