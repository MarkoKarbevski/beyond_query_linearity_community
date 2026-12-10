import argparse
import contextlib
import io
import json
import unittest
from pathlib import Path

from run_long_queue import run
from run_query_pilot import MODES, learning_rate, make_config


class D2ZTests(unittest.TestCase):
    def test_scale_override_and_unchanged_defaults(self):
        for mode in MODES:
            expected = 0.125 if mode == "original" else 0.0625
            self.assertEqual(make_config("base", mode).scale, expected)
            self.assertEqual(make_config("base", mode, attention_scale=0.125).scale, 0.125)
        for invalid in (0, -0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make_config("base", "original", attention_scale=invalid)

    def test_d2z_warmup_and_final_zero(self):
        for steps, peak in ((20000, 0.006), (60000, 0.004)):
            self.assertAlmostEqual(learning_rate(0, steps, 2000, peak, 0), peak / 2000)
            self.assertEqual(learning_rate(1999, steps, 2000, peak, 0), peak)
            self.assertEqual(learning_rate(steps - 1, steps, 2000, peak, 0), 0)
            self.assertGreater(learning_rate(steps - 2, steps, 2000, peak, 0), 0)

    def test_sweep_commands_and_budgets(self):
        root = Path(__file__).resolve().parent
        for steps, rates in ((20000, {0.004, 0.006, 0.008}), (60000, {0.003, 0.004, 0.005})):
            paths = sorted((root / "configs").glob(f"d2z_base_{steps // 1000}k_lr*.json"))
            self.assertEqual(len(paths), 3)
            self.assertEqual({json.loads(p.read_text())["lr"] for p in paths}, rates)
            for path in paths:
                capture = io.StringIO()
                args = argparse.Namespace(config=path, output=Path("unused-output"),
                                          data=Path("unused-data"), dry_run=True, resume=False)
                with contextlib.redirect_stdout(capture):
                    run(args)
                state = json.loads(capture.getvalue())
                self.assertEqual(state["tokens_per_run"], steps * 491520)
                self.assertEqual(state["config"]["min_lr"], 0)
                self.assertEqual(state["config"]["warmup"], 2000)
                self.assertEqual(len(state["jobs"]), 4)
                self.assertEqual(len({j["name"] for j in state["jobs"]}), 4)
                modes = set()
                variants = set()
                for job in state["jobs"]:
                    command = job["command"]
                    mode = command[command.index("--mode") + 1]
                    modes.add(mode)
                    variants.add((mode, float(command[command.index("--mlp-multiplier") + 1])))
                    self.assertEqual(command[command.index("--attention-scale") + 1], "0.125")
                    self.assertEqual(command[command.index("--linear-query-norm") + 1], "none")
                self.assertEqual(modes, set(MODES))
                self.assertEqual(variants, {(mode, 4.0) for mode in MODES} | {("original", 4.5)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
