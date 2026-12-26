"""R1794–95. Test marginalization, conditioning and the scoring unit."""

import unittest

import numpy as np
import rtm_trust_receipt_tool_score as score

tool = score.tool


class ToolChecks(unittest.TestCase):
    def test_uniform_channel_discards_response(self):
        a = np.array([0.6, 0.1])
        np.testing.assert_allclose(
            tool.attenuate(a, 0.23, np.array([0.0, 1.0]), 0.5), 0.23
        )
        np.testing.assert_allclose(
            tool.attenuate(a, 0.23, np.array([0.0, 1.0]), 0.1),
            [0.23, 0.1 + (0.23 - 0.1) / 9],
        )

    def test_bayes_and_swap(self):
        rng = np.random.default_rng(179401)
        z = rng.dirichlet(np.ones(8), size=(2, 4, 7))
        q = rng.dirichlet([1, 1], size=(4, 7)).transpose(2, 0, 1)
        z = np.concatenate([z, (z * q[..., None]).sum(0, keepdims=True)])
        p, err = tool.forecast(z, q, q[None])
        self.assertLess(err.max(), 1e-12)
        np.testing.assert_array_equal(p[:, 0], p[:, 1])
        other, _ = tool.forecast(z[[1, 0, 2]], q[::-1], q[None, ::-1])
        np.testing.assert_allclose(other, p[:, :, ::-1])
        with self.assertRaises(AssertionError):
            tool.forecast(z, q[::-1], q[None])

    def test_event_loss(self):
        y = np.array([[0.0, 1.0], [0.0, 0.0]])
        p = np.stack([y, 1 - y])
        for e in (0, 0.01, 0.1, 0.25, 1):
            np.testing.assert_allclose(score.loss(p, y, e), [e, e])
            np.testing.assert_allclose(score.loss(p[::-1], y, e), [1 - e, 1 - e])

    def test_mismatch_is_separate_gate(self):
        y = np.zeros((128, 7))
        valid = np.tile([True, False], 64)
        pred = np.full((len(tool.NAMES), 2, 128, 7), 0.5)
        pred[tool.NAMES.index("internal"), :, valid] = 0.1
        counts = np.ones((4, 64))
        self.assertTrue(score.panel(pred, y, 0.1, valid, counts)["pass"])
        pred[tool.NAMES.index("internal"), :, ~valid] = 0.6
        result = score.panel(pred, y, 0.1, valid, counts)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["vs"]["weight"]["gain"], 0.24)
