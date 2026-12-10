import copy
import csv
import tempfile
import unittest
from pathlib import Path

from run_query_pilot import append_csv, check_resume_metadata


class ExecutionResumeTests(unittest.TestCase):
    def test_backend_switch_preserves_experiment_guards(self):
        old = dict(model=dict(n_embd=512, mlp_hidden_size=2048), total_steps=20000,
                   tokens_per_step=491520, data={"revision": "fixture"},
                   args=dict(seed=42, lr=0.0006, min_lr=0.00006, warmup=2000, compile=False))
        new = copy.deepcopy(old)
        new["model"]["linear_query_norm"] = "none"
        self.assertFalse(check_resume_metadata(old, new))
        new["args"].update(compile=True, compile_loss_only=True)
        with self.assertRaisesRegex(ValueError, "compiler execution"):
            check_resume_metadata(old, new)
        self.assertTrue(check_resume_metadata(old, new, allow_execution_change=True))
        for field, value in (("lr", 0.006), ("seed", 43), ("warmup", 100)):
            changed = copy.deepcopy(new)
            changed["args"][field] = value
            with self.assertRaises(ValueError):
                check_resume_metadata(old, changed, allow_execution_change=True)
        for field, value in (("total_steps", 60000), ("tokens_per_step", 65536),
                             ("data", {"revision": "different"}),
                             ("model", dict(n_embd=512, mlp_hidden_size=2304, linear_query_norm="none"))):
            changed = copy.deepcopy(new)
            changed[field] = value
            with self.assertRaises(ValueError):
                check_resume_metadata(old, changed, allow_execution_change=True)

    def test_legacy_diagnostic_columns_stay_aligned(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "norms.csv"
            append_csv(path, [dict(step=1000, layer=0, linear_rms=1.2, nonlinear_rms=0.8)])
            append_csv(path, [dict(step=2000, layer=0, linear_rms=1.3,
                                   raw_linear_rms=1.3, nonlinear_rms=0.9)])
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[-1], dict(step="2000", layer="0", linear_rms="1.3", nonlinear_rms="0.9"))
            with self.assertRaises(ValueError):
                append_csv(path, [dict(step=3000, layer=0, linear_rms=1.4)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
