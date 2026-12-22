import unittest

import numpy as np
import rtm_repair_memoroute_score as s
import rtm_repair_memoroute_verify as v


class ScoreTest(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(s.exact(np.zeros(32, int)), 2**32)
        self.assertEqual(s.exact(np.full(32, 128, int)), 2)
        self.assertEqual(s.exact(np.array([1, 1, -1] + [0] * 29)), 2**32)
        with self.assertRaises(ValueError):
            s.exact(np.full(32, 129))

    def test_score(self):
        r = np.random.default_rng(1908)
        z = {
            "votes": r.integers(-1, 2, (2, 32, 4, 2, 2, 2, 2, 8)),
            "methods": s.p.METHODS,
            "hidden": r.normal(size=(2, 32, 4, 2, 2, 2)),
            "char": r.normal(size=(4, 2, 2)),
        }
        a = s.evaluate(z)
        for k, x in v.rebuild(z).items():
            np.testing.assert_allclose(a[k], x)
        self.assertFalse(a["valid"].any())
        self.assertFalse(a["unique"].any())

    def test_positive_and_negative(self):
        z = {
            "votes": np.zeros((2, 32, 4, 2, 2, 2, 2, 8), int),
            "methods": s.p.METHODS,
            "hidden": np.broadcast_to([-1.0, 1.0], (2, 32, 4, 2, 2, 2)),
            "char": np.zeros((4, 2, 2)),
        }
        x = z["votes"]
        for i in range(2):
            x[..., i, 0, :, 0] = 1 - 2 * i
            x[..., i, 0, :, 2] = 1 - 2 * i
            x[..., i, 1, :, 1] = [1, -1]
            x[..., i, 1, :, 2] = [1, -1]
        self.assertTrue(s.evaluate(z)["unique"].all())
        x[..., 5] = x[..., 2]
        self.assertTrue(s.evaluate(z)["valid"].all())
        self.assertFalse(s.evaluate(z)["unique"].any())
