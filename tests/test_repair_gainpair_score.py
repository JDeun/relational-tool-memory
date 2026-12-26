import unittest

import numpy as np
import rtm_repair_gainpair_score as s
from rtm_repair_gainpair_counts import rates


class Scores(unittest.TestCase):
    def test_path_law(self):
        rng = np.random.default_rng(7214)
        x = rng.integers(3, size=s.PATH, dtype=np.int8)
        w = rng.integers(4, size=s.PATH, dtype=np.int8)
        mass = rng.dirichlet(np.ones(17), size=(5, 5))
        idx = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        votes = rng.integers(-1, 2, size=(2, 4, 3, 8, 128))
        for args in ((idx, votes, w, mass, x), (idx, votes[:, :, 1], w, mass)):
            np.testing.assert_allclose(s.rates(*args), rates(*args), atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            s.rates(idx, votes, w, mass, x + 2)

    def test_best(self):
        idx = np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0)
        f = {
            "bank": np.zeros((2, 4, 68, 128), np.int8),
            "choice": np.zeros((2, 118, 128), np.int8),
        }
        f["bank"][:, :, 46] = 1 - 2 * idx[:, 2]
        x = np.zeros(s.PATH, np.int8)
        grid = np.zeros((2, 4, 81, 128), np.int8)
        args = idx, f, grid, x, x, np.full((5, 5, 17), 1 / 17), np.ones(2, bool)
        self.assertTrue(s.evaluate(*args)["both"])
        grid[:, :, 80, 16:] = 1 - 2 * idx[16:, 2]
        result = s.evaluate(*args)
        self.assertFalse(result["both"])
        np.testing.assert_allclose(result["delta"][1], 0, atol=1e-12)
