"""Adversarial and exhaustive small checks of the two routing bounds."""

import unittest

import numpy as np
import rtm_carry_transfer_clock as clock


class RoutingCeilings(unittest.TestCase):
    def test_interior_edge(self):
        a = np.array([[0.0], [1.0], [0.0]])
        b = np.array([[0.5], [1.0], [0.0]])
        # At t=1/3, (.5+.5t)^2 - t^2 = 1/3.
        v, h = clock.bound.envelope(a, b, 0)
        self.assertAlmostEqual(v[0], 1 / 3)
        self.assertAlmostEqual(h[0], 0.25)

    def test_grid(self):
        rng = np.random.default_rng(205201)
        a, b = rng.random((2, 3, 30))
        b[0] = a[0]
        for label in (0, 1):
            best, hard = clock.bound.envelope(a, b, label)
            grid = (
                np.array([[i, j, 80 - i - j] for i in range(81) for j in range(81 - i)])
                / 80
            )
            ref = ((grid @ b - label) ** 2 - (grid @ a - label) ** 2).max(0)
            self.assertTrue((best >= ref - 1e-13).all() and (ref >= hard - 1e-13).all())
            np.testing.assert_allclose(ref, best, atol=1e-4, rtol=0)

    def test_target_tied(self):
        a = np.full((2, 384, 2, 64), 0.5)
        b = a.copy()
        b[1, :, 0] = 0.8
        b[1, :, 1] = 0.2
        r = clock.bound.bounds(a, b, np.array([0.5, 0.5]))
        np.testing.assert_allclose(r["independentTargets"], 0.39)
        np.testing.assert_allclose(r["sameTarget"], 0.195)

    def test_interior_and_singular(self):
        x, y, f, gap = clock.solve(
            *map(
                np.array,
                (
                    [1.0, 1.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [0.2, 0.4, 0.0],
                    [0.3, 0.4, 0.0],
                ),
            )
        )
        np.testing.assert_allclose(f, [0.13, 0.16, 0.0])
        self.assertAlmostEqual(x[0], 0.2)
        self.assertAlmostEqual(y[0], 0.3)
        self.assertAlmostEqual(x[1] + y[1], 0.4)
        self.assertLess(gap.max(), 1e-10)

    def test_update_clock(self):
        steps = np.array([[0, 2]])
        slot = np.ones((1, 1, 4), int)
        y = np.array([[[0, 0, 1, 1]]])
        p = np.array([0.5, 0.2, 0.8])[:, None, None, None] * np.ones(y.shape)
        values = [
            clock.grouped(p, y, key)[0].sum() for key in clock.clocks(slot, steps)
        ]
        np.testing.assert_allclose(values, [0, 0.84, 0.84], atol=1e-14)

    def test_random_grouped(self):
        rng = np.random.default_rng(205301)
        p = rng.random((3, 80, 9, 64))
        y = rng.integers(0, 2, size=(80, 1, 64))
        key = rng.integers(0, 7000, size=p.shape[1:])
        _, gap = clock.grouped(p, y, key)
        self.assertLess(gap, 1e-10)
