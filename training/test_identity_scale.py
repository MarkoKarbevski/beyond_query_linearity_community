import argparse
import contextlib
import copy
import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model import CausalSelfAttention, GPT
from query_diagnostics import QueryDiagnostics, nonlinear_multiplier
from run_long_queue import run
from run_query_pilot import check_resume_metadata, make_config, matched_initialization
from test_query_modes import config


class IdentityScaleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def scaled_config(self):
        cfg = config("residual_gelu")
        cfg.learnable_identity_scale = True
        return cfg

    def test_nonuniform_scale_formula_gradients_and_manual_attention(self):
        attention = CausalSelfAttention(self.scaled_config())
        self.assertEqual(tuple(attention.identity_scale.shape), (32,))
        self.assertEqual(tuple(attention.c_attn.weight.shape), (64, 32))
        with torch.no_grad():
            attention.identity_scale.copy_(torch.linspace(-0.5, 2.0, 32))
        x = torch.randn(2, 7, 32, requires_grad=True)
        k, v = attention.c_attn(x).split(32, dim=-1)
        nonlinear = attention.residual_layernorm_output(attention.residual_out(
            F.gelu(attention.residual_in(attention.residual_rmsnorm_input(x)))))
        q = (x * attention.identity_scale + nonlinear) / 2
        q, k, v = [t.view(2, 7, 4, 8).transpose(1, 2) for t in (q, k, v)]
        expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        expected = attention.c_proj(expected.transpose(1, 2).contiguous().view(2, 7, 32))
        actual = attention(x)
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        for grad in (attention.identity_scale.grad, attention.residual_layernorm_output.weight.grad,
                     attention.residual_in.weight.grad, attention.residual_out.weight.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)
        attention.register_buffer("bias", torch.ones(16, 16).tril().view(1, 1, 16, 16))
        attention.flash = False
        torch.testing.assert_close(attention(x), actual.detach(), atol=1e-6, rtol=1e-5)

    def test_ones_preserve_initial_outputs_and_shared_parameters(self):
        plain = GPT(config("residual_gelu"))
        scaled = GPT(self.scaled_config())
        for model in (plain, scaled):
            matched_initialization(model, 42)
        original = dict(plain.named_parameters())
        for name, parameter in scaled.named_parameters():
            if name in original:
                torch.testing.assert_close(parameter, original[name], atol=0, rtol=0)
            else:
                self.assertTrue(name.endswith("identity_scale"))
                torch.testing.assert_close(parameter, torch.ones_like(parameter), atol=0, rtol=0)
        self.assertIsNot(scaled.transformer.h[0].attn.identity_scale,
                         scaled.transformer.h[1].attn.identity_scale)
        tokens = torch.randint(128, (2, 7))
        torch.testing.assert_close(scaled(tokens, tokens)[0], plain(tokens, tokens)[0], atol=0, rtol=0)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(scaled(tokens, tokens)[0], plain(tokens, tokens)[0], atol=0, rtol=0)
        for size, added in (("small", 3072), ("base", 9216)):
            with torch.device("meta"):
                original_model = GPT(make_config(size, "residual_gelu"))
                scaled_model = GPT(make_config(size, "residual_gelu", learnable_identity_scale=True))
            self.assertEqual(sum(p.numel() for p in scaled_model.parameters()) -
                             sum(p.numel() for p in original_model.parameters()), added)

    def test_optimizer_updates_scale_and_checkpoint_continues_identically(self):
        model = GPT(self.scaled_config())
        optimizer = model.configure_optimizers(0.1, 6e-4, (0.9, 0.95), "cpu")
        scales = [block.attn.identity_scale for block in model.transformer.h]
        for scale in scales:
            groups = [g for g in optimizer.param_groups if any(p is scale for p in g["params"])]
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["weight_decay"], 0.0)
        tokens = torch.randint(128, (2, 7))

        def update(m, opt):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                _, loss = m(tokens, tokens)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

        update(model, optimizer)
        for scale in scales:
            self.assertFalse(torch.equal(scale, torch.ones_like(scale)))
        stream = io.BytesIO()
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict()), stream)
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True)
        restored = GPT(self.scaled_config())
        restored.load_state_dict(checkpoint["model"], strict=True)
        restored_optimizer = restored.configure_optimizers(0.1, 6e-4, (0.9, 0.95), "cpu")
        restored_optimizer.load_state_dict(checkpoint["optimizer"])
        update(model, optimizer)
        update(restored, restored_optimizer)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, restored.state_dict()[name], atol=0, rtol=0)

    def test_diagnostics_measure_scaled_identity_and_ablation_keeps_it(self):
        model = GPT(self.scaled_config()).eval()
        attention = model.transformer.h[0].attn
        with torch.no_grad():
            attention.identity_scale.copy_(torch.linspace(0.5, 2.0, 32))
        tokens = torch.randint(128, (2, 7))
        with torch.no_grad():
            x = model.transformer.wte(tokens) + model.transformer.wpe(torch.arange(7))
            x = model.transformer.h[0].ln_1(x)
            expected = model(tokens, tokens)[0]
            with QueryDiagnostics(model) as monitor:
                actual = model(tokens, tokens)[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        row = monitor.rows(0)[0]
        self.assertAlmostEqual(row["raw_linear_rms"], x.square().mean().sqrt().item(), places=6)
        self.assertAlmostEqual(row["linear_rms"], (x * attention.identity_scale).square().mean().sqrt().item(), places=6)
        self.assertAlmostEqual(row["nonlinear_linear_rms_ratio"], row["nonlinear_rms"] / row["linear_rms"])
        self.assertEqual(row["identity_scale_min"], 0.5)
        self.assertEqual(row["identity_scale_max"], 2.0)
        self.assertAlmostEqual(row["identity_scale_mean"], 1.25)
        self.assertAlmostEqual(row["identity_scale_l2"], attention.identity_scale.norm().item())
        self.assertIsNone(row["wq_frobenius"])
        with torch.no_grad(), nonlinear_multiplier(model, 0), QueryDiagnostics(model) as ablated:
            model(tokens, tokens)
        self.assertEqual(ablated.rows(0)[0]["nonlinear_rms"], 0.0)
        self.assertEqual(ablated.rows(0)[0]["linear_rms"], row["linear_rms"])

    def test_resume_guard_accepts_old_disabled_metadata_and_rejects_switch(self):
        current = dict(model=asdict(config("residual_gelu")), total_steps=20000,
                       tokens_per_step=491520, data={"revision": "fixture"},
                       args=dict(seed=42, lr=6e-4, min_lr=6e-5, warmup=2000, compile=False))
        old = copy.deepcopy(current)
        old["model"].pop("learnable_identity_scale")
        check_resume_metadata(old, current)
        learned = copy.deepcopy(current)
        learned["model"]["learnable_identity_scale"] = True
        for previous, target in ((old, learned), (learned, current)):
            with self.assertRaisesRegex(ValueError, "Resume mismatch: model"):
                check_resume_metadata(previous, target)
        check_resume_metadata(learned, learned)
        for key, changed in (("seed", 43), ("lr", 1e-3), ("min_lr", 0.0),
                             ("warmup", 1000), ("compile", True)):
            altered = copy.deepcopy(current)
            altered["args"][key] = changed
            with self.assertRaisesRegex(ValueError, "Resume mismatch: " + key):
                check_resume_metadata(old, altered)

    def test_queue_flag_names_and_original_configuration(self):
        root = Path(__file__).resolve().parent
        for filename, count, learned in (("identity_scaled_query_20k.json", 2, True),
                                          ("linear_query_20k.json", 6, False)):
            args = argparse.Namespace(config=root / "configs" / filename, output=Path("unused-output"),
                                      data=Path("unused-data"), dry_run=True, resume=False)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                run(args)
            state = json.loads(capture.getvalue())
            self.assertEqual(len(state["jobs"]), count)
            self.assertEqual(state["tokens_per_run"], 9_830_400_000)
            self.assertEqual(state["config"]["warmup"], 2000)
            for job in state["jobs"]:
                command = job["command"]
                self.assertEqual("--learnable-identity-scale" in command, learned)
                size = command[command.index("--size") + 1]
                mode = command[command.index("--mode") + 1]
                self.assertEqual(job["name"], f"{size}_{mode}" + ("_identity_scaled" if learned else ""))
                self.assertNotIn("--compile", command)
        invalid = json.loads((root / "configs/identity_scaled_query_20k.json").read_text())
        invalid["modes"] = ["original"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            path.write_text(json.dumps(invalid))
            args.config = path
            with self.assertRaisesRegex(ValueError, "requires residual_gelu"):
                run(args)

    def test_rejects_unsupported_modes_and_non_boolean_flags(self):
        for mode in ("original", "linear_plus_nonlinear", "identity", "residual"):
            cfg = config(mode)
            cfg.learnable_identity_scale = True
            with self.assertRaisesRegex(ValueError, "requires residual_gelu"):
                CausalSelfAttention(cfg)
        for invalid in ("false", 1, None):
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                make_config("small", "residual_gelu", learnable_identity_scale=invalid)
        cfg = make_config("small", "residual_gelu", learnable_identity_scale=True)
        self.assertEqual(cfg.scale, 0.0625)


if __name__ == "__main__":
    unittest.main(verbosity=2)
