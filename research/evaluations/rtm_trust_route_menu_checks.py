"""Prove per-pair minima and resampling dominance on small path sets."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_route_menu as menu


class Menu(unittest.TestCase):
    def test_path_bound(self):
        rng = np.random.default_rng(1316)
        losses = rng.uniform(size=(3, 2, 4))
        ok = rng.uniform(size=(3, 4, 4)) > 0.5
        ok |= np.eye(4, dtype=bool)
        b = menu.bounds(losses, ok)
        weights = rng.multinomial(3, [1 / 3] * 3, size=10)
        for mode, limit in b.items():
            opt = []
            for n in range(3):
                opt.append(
                    [
                        (losses[n, 0, i] + losses[n, 1, j]) / 2
                        for i, j in product(range(4), repeat=2)
                        if mode == "free"
                        or i == j
                        or (mode == "causal" and ok[n, i, j])
                    ]
                )
            np.testing.assert_allclose(limit, [min(v) for v in opt], rtol=0, atol=1e-12)
            feasible = np.array(list(product(*opt)))
            self.assertTrue(
                (weights @ feasible.T >= (weights @ limit)[:, None] - 1e-12).all()
            )
