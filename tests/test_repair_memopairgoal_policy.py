import unittest

import numpy as np
import rtm_repair_memopairgoal_policy as p


class TestObjective(unittest.TestCase):
    def test_mass(self):
        law = p.laws((0.2,))
        np.testing.assert_allclose(law[0], p.prev.model.LAW)
        a = np.zeros((2, 1, 3, 4))
        a[0, 0, 0, 0] = 1
        a[1, 0, 2, 1] = 1
        trans = law[..., np.bitwise_xor.outer(np.arange(4), np.arange(4))]
        forecast = p.predict(a, trans)
        v = p.values(a, forecast, law)
        np.testing.assert_allclose(v[:, :2], p.prev.values(a[:, 0], forecast[:, 0]))
        np.testing.assert_allclose(
            v[:, 2],
            1
            + forecast.sum((1, 2))[np.arange(2), [0, 1]]
            + forecast.sum((1, 2))[np.arange(2), [3, 2]],
        )

    def test_unseen(self):
        a = np.array(list(np.ndindex(*([2] * 8))), np.int8).reshape(-1, 4, 2)
        start = np.zeros((len(a), 2), np.int8)
        for goal in ("relation", "records", "early"):
            x, obs, v, m = p.play(start, a, p.RATES, goal)
            y, seen, u, q = p.play(start, np.where(obs < 0, 1 - a, a), p.RATES, goal)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(obs, seen)
            np.testing.assert_array_equal(v, u)
            np.testing.assert_array_equal(m, q)

    def test_reversal(self):
        x = np.zeros((1, 1, 3, 4))
        x[0, 0, 0, 0] = 1.0
        law = p.laws((0.44,))
        f = p.predict(x, law[..., np.bitwise_xor.outer(np.arange(4), np.arange(4))])
        y = p.values(x, f, law)
        self.assertGreater(y[0, 2], 1.8)
        self.assertLess(y[0, 1], 1.2)

    def test_invariants(self):
        rng = np.random.default_rng(34)
        a = rng.integers(0, 2, size=(48, 32, 2), dtype=np.int8)
        x, d, obs, flip, estimate = p.compare(a[:, 0], a)
        self.assertFalse(flip[:, :, 1:5].any())
        np.testing.assert_array_equal(x[:, :, 4], x[:, :, 5])
        np.testing.assert_array_equal(obs[:, :, 4], obs[:, :, 5])
        np.testing.assert_array_equal(d[:, :, 4:6], True)
        np.testing.assert_array_equal(
            estimate[..., 2] + 1e-12 >= estimate[..., 1], True
        )
        with self.assertRaises(ValueError):
            p.play(a[:, 0], a[:, 1:], p.RATES, "records")
