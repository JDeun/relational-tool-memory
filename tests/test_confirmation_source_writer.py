import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_writer as study
import torch


class WriterTest(unittest.TestCase):
    def test_head_replacement_preserves_timing_and_original(self):
        params = study.core.init(0)
        original = [x.detach().clone() for x in params]
        theta = np.arange(9, dtype=np.float64)
        new = study.risk_params(params, theta)
        torch.testing.assert_close(new[3][:, 1:], original[3][:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(new[4][1:], original[4][1:], rtol=0, atol=0)
        np.testing.assert_array_equal(new[3][:, 0], theta[:8])
        self.assertEqual(new[4][0].item(), 8)
        for a, b in zip(params, original, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertFalse(any(x.requires_grad for x in new))

    def test_hash_pinning(self):
        q = study.hashes("qwen")
        g = study.hashes("gemma")
        self.assertEqual(q[2:], g[2:])
        self.assertNotEqual(q[0], g[0])
        self.assertNotEqual(q[1], g[1])
        self.assertTrue(all(len(k) == 64 for k in (*q, *g)))
