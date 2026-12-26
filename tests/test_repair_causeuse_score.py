import unittest

import numpy as np
from rtm_repair_causeuse_counts import totals
from rtm_repair_causeuse_score import evaluate


class Integrate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7163)
        bank = rng.integers(-1, 2, (2, 4, 25, 128), dtype=np.int8)
        state = rng.integers(0, 4, (17, 4, 2, 2, 2, 7, 16), dtype=np.int8)
        state[..., :5, :] = state[:1, ..., :5, :]
        mass = rng.dirichlet(np.ones(17), (2, 5, 5))
        index = np.array(list(np.ndindex(8, 2, 8)))
        index[:, 2] %= 2
        self.args = bank, state, mass, index, np.array([True, False])

    def test_independent_count(self):
        actual = evaluate(*self.args)
        for k, x in totals(*self.args).items():
            np.testing.assert_allclose(actual[k], x, atol=1e-12, rtol=0)

    def test_fixed_leak(self):
        state = self.args[1]
        state[5, 0, 0, 0, 0, 3, 2] ^= 1
        with self.assertRaises(ValueError):
            evaluate(*self.args)

    def test_bad_controls(self):
        self.args[2][0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            evaluate(*self.args)
