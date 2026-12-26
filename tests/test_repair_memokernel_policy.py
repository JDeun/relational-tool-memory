import unittest

import numpy as np
import rtm_repair_memokernel_policy as p


class TestKernel(unittest.TestCase):
    def test_orientation(self):
        x = np.full((4, 1024, 2, 6), 0.125)
        f = p.features(x)
        np.testing.assert_allclose(
            f[:, 0].reshape(4, -1)[0],
            (1 - 2 * p.src.ROWS[:, 4]) * (np.tanh(2) / 2) ** 2,
        )
        np.testing.assert_array_equal(x, 0.125)

    def test_zero(self):
        old = {
            "signals": np.zeros((4, 2, 1024, 2, 6)),
            "logits": np.zeros((4, 3, 1024, 2)),
            "off": np.zeros((1024, 2)),
        }
        new = {"signals": np.ones((4, 1024, 2, 6))}
        z = p.policy([old, old], [new, new])
        for value in z.values():
            np.testing.assert_array_equal(value, 0)

    def test_known(self):
        np.testing.assert_allclose(p.fit(np.eye(2), np.array([1.1, -2.2])), [1, -2])
        self.assertEqual(p.CHANNEL.sum(), 12)
        with self.assertRaises(ValueError):
            p.features(np.zeros((4, 1024, 6, 2)))

    def test_heldout(self):
        rng = np.random.default_rng(43)
        old = {
            "signals": rng.normal(size=(4, 2, 1024, 2, 6)),
            "logits": rng.normal(size=(4, 3, 1024, 2)),
            "off": rng.normal(size=(1024, 2)),
        }
        x = rng.normal(size=(4, 1024, 2, 6))
        a, u = p.predict(old, {"signals": x})
        b, v = p.predict(old, {"signals": x * np.array([[1], [-1]])})
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(u, -v)
        np.testing.assert_array_equal(a.reshape(4, -1)[2:, ~p.CHANNEL], 0)
