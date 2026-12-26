import unittest

import numpy as np
import rtm_repair_trustshift_policy as src
import rtm_repair_trustshift_score as audit


class ChangeTest(unittest.TestCase):
    def test_fresh_invariant_to_old_sign(self):
        x = src.inference(
            np.array([[0, 0, 0], [16, 0, 0], [0, 5, 4], [16, 5, 4]]), src.QUALITY[0]
        )
        np.testing.assert_allclose(x[::2, 4], x[1::2, 4])
        np.testing.assert_allclose(x[0, 4], np.ones(3) / 3)
        np.testing.assert_allclose(x[:, 0], np.tile([0, 1, 0], (4, 1)))
        self.assertGreater(x[1, 1, 0], x[0, 1, 0])
        with self.assertRaises(ValueError):
            src.inference(np.array([[0, 4, 5]]), src.QUALITY[0])

    def test_likelihood_and_probability(self):
        q = src.QUALITY[0]
        p = src.probability(np.array([0.0, 1.0, -1.0]), q)
        np.testing.assert_allclose(p[0], np.where(src.SIGNS == 1, q, 1 - q))
        np.testing.assert_allclose(p[:, ::-1], 1 - p)
        np.testing.assert_allclose(p[1, :, 0], p[1, :, 1])
        np.testing.assert_allclose(p[2, :, 0], 1 - p[2, :, 1])
        for c in (-1, 0, 1):
            x = audit.losses(p[None], q, c)
            np.testing.assert_allclose(x[0, 0, :, 0], q)
            np.testing.assert_allclose(x[0, 0, :, 1], q * (1 - q))
        with self.assertRaises(ValueError):
            src.probability(np.array([1.1]), q)

    def test_replay_under_full_symmetry(self):
        x = src.report()[1]
        y = audit.evaluate(x)
        self.assertTrue(y["freshBest"].all())
        for j, q in enumerate(src.QUALITY):
            np.testing.assert_allclose(y["accuracy"][j, :, :, 0], q.mean())
            np.testing.assert_allclose(
                y["accuracy"][j, 0, :, 4], y["accuracy"][j, 2, :, 4]
            )
            np.testing.assert_allclose(y["brier"][j, 0, :, 4], y["brier"][j, 2, :, 4])
        self.assertEqual(len(set(map(tuple, x["tools"]))), 30)

    def test_counts(self):
        k = np.arange(21)
        y = audit.binomial(np.full_like(k, 20), k, 0.5)
        self.assertAlmostEqual(y.sum(), 1.0)
        np.testing.assert_array_equal(y, y[::-1])
