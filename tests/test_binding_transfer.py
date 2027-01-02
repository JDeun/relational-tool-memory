"""Check reversible indexing, matched shams and resampling for the transfer."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_binding_transfer_score as study


class TestBindingTransfer(unittest.TestCase):
    def test_unique_inverse(self):
        x = np.arange(3 * 7 * 16).reshape(3, 7, 2, 8)
        data, indices = study.transfer.combine([x, x[:, :2]], None, None)
        self.assertEqual(len(data["x"]), 21)
        np.testing.assert_array_equal(indices[0][:, :2], indices[1])
        np.testing.assert_array_equal(data["x"][indices[0]], x)

    def test_shared_draw(self):
        values = np.random.default_rng(1011).normal(size=(4, 2, 128, 2, 3, 7))
        values[:, :, :, 1] = -values[:, :, :, 0]
        with patch.object(study, "DRAWS", 120):
            mu, se, valid, crit = study.bands(values)
        self.assertEqual(mu.shape, (5, 3, 7))
        self.assertLess(abs(mu[-1]).max(), 1e-15)
        self.assertLess(abs(se[-1]).max(), 1e-15)
        self.assertFalse(valid[-1].any())
        self.assertTrue(crit > 0)

    def test_gemma_changes_internal_only(self):
        qwen = np.zeros((3, 2, 5, 2, 4, 2))
        qwen[:, 1, :, 0] = 2
        gemma = np.ones((3, 5, 4, 2))

        def fake_panel(i, doc, labels, values, result):
            m = result[0, :, 0, :, 0, 0]
            z = np.zeros((2, 128, 2, 2, 7))
            z[..., 0] = m[:, 0]
            z[..., 1] = m[:, 1]
            return {"set": m.tolist()}, z

        with patch.object(study.prior, "panel", fake_panel):
            g, z = study.panel(0, None, None, None, qwen, gemma)
        np.testing.assert_array_equal(g["set"], [[0, 0], [1, 0], [2, 0]])
        np.testing.assert_array_equal(z[0, 0, 0, :, 0], [0, 1, 2])
        self.assertFalse(z[..., 1].any())
