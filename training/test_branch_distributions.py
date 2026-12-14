import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from inspect_query_branches import BranchCapture, branch_statistics, sample_sequences, sequence_statistics
from model import GPT
from test_query_modes import config


class BranchDistributionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_token_and_sequence_norms_are_distinct_and_correct(self):
        a = torch.tensor([[[3., 4.], [0., 2.], [0., 0.]]])
        b = torch.tensor([[[0., 5.], [0., -6.], [0., 0.]]])
        stats = branch_statistics(a, b)
        np.testing.assert_allclose(stats[0, :2, 0], [5, 2])
        np.testing.assert_allclose(stats[0, :2, 1], [5, 6])
        np.testing.assert_allclose(stats[0, :2, 2], [.5, .25])
        np.testing.assert_allclose(stats[0, :2, 3], [.8, -1])
        self.assertTrue(np.isnan(stats[0, 2, 2]))
        aa, bb, share = sequence_statistics(stats[:, None])
        self.assertAlmostEqual(aa[0, 0], np.sqrt(29))
        self.assertAlmostEqual(bb[0, 0], np.sqrt(61))
        self.assertAlmostEqual(share[0, 0], np.sqrt(29) / (np.sqrt(29) + np.sqrt(61)))

    def test_hooks_preserve_outputs_and_measure_actual_scaled_branch(self):
        for mode, learned, normalized in [('residual_gelu', False, False), ('residual_gelu', True, False),
                                            ('linear_plus_nonlinear', False, False), ('linear_plus_nonlinear', False, True)]:
            cfg = config(mode)
            cfg.learnable_identity_scale = learned
            cfg.linear_query_norm = 'layernorm' if normalized else 'none'
            model = GPT(cfg).eval()
            attn = model.transformer.h[0].attn
            with torch.no_grad():
                if learned:
                    attn.identity_scale.copy_(torch.linspace(-1, 2, 32))
                tokens = torch.randint(128, (2, 7))
                expected = model(tokens)[0]
                x = model.transformer.h[0].ln_1(model.transformer.wte(tokens) + model.transformer.wpe(torch.arange(7)))
                if mode == 'residual_gelu':
                    linear = x * attn.identity_scale if learned else x
                else:
                    linear = attn.c_attn(x)[..., :32]
                    if normalized:
                        linear = attn.query_layernorm_output(linear)
                f = attn.residual_layernorm_output(attn.residual_out(torch.nn.functional.gelu(
                    attn.residual_in(attn.residual_rmsnorm_input(x)))))
                with BranchCapture(model) as monitor:
                    actual = model(tokens)[0]
                    captured = monitor.batch()
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(captured.shape, (2, 2, 7, 4))
                np.testing.assert_allclose(captured[:, 0], branch_statistics(linear, f))
                self.assertEqual(len(attn._forward_pre_hooks), 0)
                self.assertEqual(len(attn.residual_layernorm_output._forward_hooks), 0)

    def test_sampling_matches_validation_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'val.bin'
            data = np.arange(101, dtype='<u2')
            data.tofile(path)
            tokens, starts = sample_sequences(path, 10, 4, 1729)
            np.testing.assert_array_equal(starts, np.random.default_rng(1729).permutation(10)[:4] * 10)
            for row, start in zip(tokens, starts):
                np.testing.assert_array_equal(row, data[start:start + 10])
            with self.assertRaises(ValueError):
                sample_sequences(path, 10, 11, 1729)


if __name__ == '__main__':
    unittest.main(verbosity=2)
