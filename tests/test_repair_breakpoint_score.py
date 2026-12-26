import unittest

import numpy as np
import rtm_repair_breakpoint_score as s
from rtm_repair_breakpoint_counts import reduce_votes


class Grade(unittest.TestCase):
    def test_root(self):
        gain = np.tile(
            np.array([[-0.1, 0], [0.1, 0.3], [0.2, 0.2], [0.3, 0.1]]), (7, 1, 1)
        )
        roots = s.boundary(gain)["root"]
        np.testing.assert_allclose(
            roots[:, :, 0], np.tile([2 / 3, 0.5, 2 / 3, 0.75], (8, 1))
        )
        self.assertTrue((roots[:, :, 1] == -1).all())

    def test_absolute(self):
        a = np.full((7, 4, 2, 2, 85), 0.5)
        a[..., 2] = 0.54
        y = s.summarize(a)
        self.assertTrue(y["robust"].all())
        self.assertFalse(y["chosen"].any())
        a[1:, ..., 8] = 0.6
        y = s.summarize(a)
        self.assertTrue((y["chosen"] == 4).all())
        self.assertFalse(y["robust"][..., -1].any())
        self.assertTrue(y["robust"][..., :-1].all())

    def test_independent(self):
        rng = np.random.default_rng(7319)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        index = np.stack([rng.permutation(idx) for _ in range(7)])
        dim = (7, 17, 4, 2, 2, 2, 16)
        f = {
            "state": rng.integers(4, size=dim),
            "calls": rng.integers(3, size=dim),
            "raw": rng.integers(-1, 2, size=(7, 2, 4, 128, 85), dtype=np.int8),
        }
        mass = rng.dirichlet(np.ones(17), (5, 5))
        x = s.condition(index, f, mass)
        for k, a in reduce_votes(index, f, mass).items():
            np.testing.assert_allclose(a, x[k], rtol=0, atol=1e-11)
