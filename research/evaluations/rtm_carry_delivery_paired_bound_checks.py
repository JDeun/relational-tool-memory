"""Independent enumeration of sibling actions and small complete policies."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_paired_bound as study


class PairBoundTests(unittest.TestCase):
    def test_ties_and_radius(self):
        grid = np.arange(-1.75, 2, 0.25)
        for a, b, d in itertools.product(
            [-2.0, -0.5, 0.0, 0.5, 2.0], [-2.0, -0.5, 0.0, 0.5, 2.0], [-0.5, 0.0, 0.5]
        ):
            t0, t1, free, same = study.options(*[np.array([v]) for v in (a, b, d)])
            for mask, points in (
                (free, grid),
                (same, grid[(grid == 0) | (np.sign(grid) == np.sign(d))]),
            ):
                observed = set(zip(t0[mask], t1[mask], strict=True))
                expected = {(a + s >= 0, b - s >= 0) for s in points}
                self.assertEqual(observed, expected)

    def test_full_tree(self):
        rng = np.random.default_rng(196201)
        for _ in range(6):
            g = rng.normal(size=(3, 8))
            q = rng.dirichlet(np.ones(8))
            b = rng.integers(-4, 5, size=6) * 0.5
            delta = np.array([0.5, -0.5, -0.5, 0, 0.5, 0])

            def score(d, b=b, q=q, g=g):
                x, y, z = d
                take = b + np.array([x, -x, y, z, -y, -z]) >= 0
                return sum(
                    q[i] * g[0 if take[i % 2] else (1 if take[2 + i % 4] else 2), i]
                    for i in range(8)
                )

            s = delta[[0, 2, 3]]
            full = np.arange(-1.75, 2, 0.25)
            signed = [full[(full == 0) | (np.sign(full) == np.sign(x))] for x in s]
            toggle = [[0, x] for x in s]
            expected = [score([0] * 3), score(s), score(-s)] + [
                max(map(score, itertools.product(*moves)))
                for moves in (toggle, signed, [full] * 3)
            ]
            np.testing.assert_allclose(
                study.solve(g, q, b, delta), expected, atol=1e-12, rtol=0
            )
