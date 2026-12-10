import argparse
import contextlib
import io
import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from model import GPT
from run_long_queue import run
from run_query_pilot import make_config, matched_initialization


class WideMLPTests(unittest.TestCase):
    def test_widths_parameter_counts_and_linear_attention(self):
        for size, width, expected_wide, expected_combined in (
            ("small", 512, 46_733_824, 46_739_968),
            ("base", 768, 131_451_648, 131_470_080),
        ):
            standard = make_config(size, "original")
            wide = make_config(size, "original", mlp_multiplier=4.5)
            self.assertEqual(wide.mlp_hidden_size, int(4.5 * width))
            self.assertEqual({k for k in asdict(standard) if asdict(standard)[k] != asdict(wide)[k]},
                             {"mlp_hidden_size"})
            with torch.device("meta"):
                model = GPT(wide)
                combined = GPT(make_config(size, "linear_plus_nonlinear"))
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected_wide)
            self.assertEqual(sum(p.numel() for p in combined.parameters()), expected_combined)
            block = model.transformer.h[0]
            self.assertEqual(tuple(block.attn.c_attn.weight.shape), (3 * width, width))
            self.assertEqual(tuple(block.mlp.c_fc.weight.shape), (int(4.5 * width), width))
            self.assertFalse(hasattr(block.attn, "residual_in"))
        for invalid in (0, -1, float("nan"), float("inf"), 4.1):
            with self.assertRaises(ValueError):
                make_config("small", "original", mlp_multiplier=invalid)

    def test_unchanged_shared_initialization_and_wide_gradients(self):
        torch.set_num_threads(2)
        config = replace(make_config("small", "original"), n_layer=2, n_embd=32,
                         num_heads=4, head_size=8, mlp_hidden_size=128,
                         vocab_size=128, block_size=16)
        standard = GPT(config)
        wide = GPT(replace(config, mlp_hidden_size=144))
        for model in (standard, wide):
            matched_initialization(model, 42)
        original_parameters = dict(standard.named_parameters())
        for name, parameter in wide.named_parameters():
            if ".mlp." not in name:
                torch.testing.assert_close(parameter, original_parameters[name], atol=0, rtol=0)
        x, y = torch.randint(0, 128, (2, 8)), torch.randint(0, 128, (2, 8))
        _, loss = wide(x, y)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for block in wide.transformer.h:
            for gradient in (block.mlp.c_fc.weight.grad[128:], block.mlp.c_proj.weight.grad[:, 128:],
                             block.attn.c_attn.weight.grad[:32]):
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().max().item(), 0)

    def test_wide_queue_and_existing_run_names(self):
        root = Path(__file__).resolve().parent
        for filename, count, suffix in (("linear_wide_mlp_20k.json", 2, "_mlp4p5x"),
                                         ("linear_query_20k.json", 6, "")):
            args = argparse.Namespace(config=root / "configs" / filename, output=Path("unused-output"),
                                      data=Path("unused-data"), dry_run=True, resume=False)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                run(args)
            state = json.loads(capture.getvalue())
            self.assertEqual(len(state["jobs"]), count)
            self.assertEqual(state["tokens_per_run"], 9_830_400_000)
            for job in state["jobs"]:
                command = job["command"]
                size = command[command.index("--size") + 1]
                mode = command[command.index("--mode") + 1]
                self.assertEqual(job["name"], f"{size}_{mode}{suffix}")
                self.assertEqual(float(command[command.index("--mlp-multiplier") + 1]),
                                 4.5 if suffix else 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
