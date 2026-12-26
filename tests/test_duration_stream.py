import unittest

import numpy as np

from research.runtime.rtm_duration_stream import advance, replay


class TestStream(unittest.TestCase):
    def test_reference(self):
        r = np.array([-0.7, 1.0, 0.0, 0.2])
        q, g = replay(r)
        for i in range(len(r)):
            self.assertAlmostEqual(q[2, i], 1 / (1 + np.exp(-r[:i].sum())))
        raw = np.log(1 - q + q * np.exp(r))
        np.testing.assert_allclose(g, raw - raw[1], atol=1e-14)
        self.assertAlmostEqual(q[0, 1], 0.05 + 0.9 * q[2, 1])
        np.testing.assert_array_equal(q[:4, 0], 0.5)

    def test_prefix_and_bounds(self):
        x = np.array([0.0, 1000.0, -1000.0, -0.2])
        q, g = replay(x)
        self.assertTrue(np.isfinite(g).all())
        self.assertTrue(((q[0] >= 0.05) & (q[0] <= 0.95 + 1e-15)).all())
        np.testing.assert_array_equal(
            q[:, :3], replay(x * [1.0, 1.0, 0.0, 0.0])[0][:, :3]
        )
        with self.assertRaises(ValueError):
            advance(np.zeros(2), x[:2])
        with self.assertRaises(ValueError):
            replay(np.array([np.inf, 0.0]))
