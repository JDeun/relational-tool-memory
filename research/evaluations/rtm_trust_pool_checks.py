import unittest

import numpy as np
import rtm_trust_pool as study


class Pool(unittest.TestCase):
    def test_strength(self):
        for k in range(9):
            s = [1000.0] * k + [-1000.0] * (8 - k)
            a, b = study.infer(s)
            self.assertAlmostEqual(a, (k + 1) / 10)
            self.assertAlmostEqual(b, k / 8)
        self.assertAlmostEqual(study.infer([0.0] * 8)[0], 0.5)
        with self.assertRaises(AssertionError):
            study.infer([np.inf] * 8)

    def test_symmetry(self):
        s = np.random.default_rng(140701).normal(size=8)
        np.testing.assert_allclose(study.infer(s), study.infer(s[::-1]))
        np.testing.assert_allclose(study.infer(s), 1 - np.array(study.infer(-s)))

    def test_balance(self):
        flags = [True, True, False, False] * 4
        for k in (1, 2, 3):
            selections = [study.select(1381, flags, k, i) for i in range(4)]
            for col, linked in enumerate(flags):
                self.assertEqual(
                    sum(col in s for s in selections), k if linked else 4 - k
                )
        with self.assertRaises(AssertionError):
            study.select(1381, [True] * 16, 1, 1)
