import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_owt import prepare
from run_query_pilot import learning_rate, training_plan


class LongTrainingTests(unittest.TestCase):
    def test_exact_schedule_and_token_budgets(self):
        for steps in (20_000, 60_000):
            args = argparse.Namespace(micro_batch=12, accumulation=40, block_size=1024,
                                      eval_every=1000, eval_batches=16, log_every=100,
                                      steps=steps, tokens=None, warmup=2000, lr=6e-4, min_lr=6e-5)
            resolved, tokens = training_plan(args)
            self.assertEqual(resolved, steps)
            self.assertEqual(tokens, 491_520)
            self.assertEqual(resolved * tokens, 9_830_400_000 if steps == 20_000 else 29_491_200_000)
            self.assertAlmostEqual(learning_rate(0, steps, 2000, 6e-4, 6e-5), 3e-7)
            self.assertAlmostEqual(learning_rate(1999, steps, 2000, 6e-4, 6e-5), 6e-4)
            self.assertAlmostEqual(learning_rate(steps - 1, steps, 2000, 6e-4, 6e-5), 6e-5)
            args.steps = 1000
            with self.assertRaisesRegex(ValueError, "warmup is never shortened"):
                training_plan(args)

    def test_full_data_resume_deduplication_and_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            texts = [f"OpenWebText fixture document number {i}." for i in range(200)]
            train = [t for t in texts if int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big") % 50 != 0]
            val = [t for t in texts if int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big") % 50 == 0]
            self.assertTrue(val)
            files = [f"plain_text/train/{i:04d}.parquet" for i in range(3)]
            chunks = [train[:8] + val[:1], train[8:16] + train[:2], train[16:24] + train[8:10]]
            locations = {}
            for index, (name, chunk) in enumerate(zip(files, chunks)):
                location = root / f"{index}.parquet"
                pq.write_table(pa.table({"text": chunk}), location)
                locations[name] = str(location)
            failed = False
            calls = 0

            def download(dataset, filename, **kwargs):
                nonlocal failed, calls
                calls += 1
                if calls == 2 and not failed:
                    failed = True
                    raise OSError("Simulated interrupted download")
                return locations[filename]

            with patch("prepare_owt.HfApi") as api, patch("prepare_owt.hf_hub_download", side_effect=download):
                api.return_value.list_repo_files.return_value = files
                with self.assertRaisesRegex(OSError, "interrupted"):
                    prepare(root / "resumed", revision="fixture", val_tokens=2)
                with (root / "resumed/train.bin.partial").open("ab") as handle:
                    handle.write(b"uncommitted interrupted write")
                prepare(root / "resumed", revision="fixture", val_tokens=2)
                prepare(root / "clean", revision="fixture", val_tokens=2)
                prepare(root / "resumed", revision="fixture", val_tokens=2)
            for name in ("train.bin", "val.bin", "manifest.json"):
                self.assertEqual((root / "resumed" / name).read_bytes(), (root / "clean" / name).read_bytes())
            manifest = json.loads((root / "resumed/manifest.json").read_text())
            self.assertTrue(manifest["all_training_shards"])
            self.assertEqual(len(manifest["files"]), 3)
            self.assertEqual(manifest["duplicates"], 4)
            self.assertEqual(manifest["documents"]["train"], 24)
            self.assertEqual(manifest["counts"]["val"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
