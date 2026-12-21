import unittest

import numpy as np
import rtm_repair_guardedit_policy as p


class Stability(unittest.TestCase):
    def test_thresholds(self):
        q = np.arange(1, 100) / 100
        for c in (0, 0.25, 0.375, 0.5, 0.75, 1):
            minus = -np.ones_like(q)
            pair = p.switch(q, c, minus, minus)
            np.testing.assert_array_equal(pair, c < 0.375)
            one = p.switch(q, c, minus, -minus)
            np.testing.assert_array_equal(one[:, 0], q < 5 / (13 - 8 * c) - 1e-12)
            self.assertFalse(one[:, 1].any())

    def test_degenerate_and_grid(self):
        grid = np.linspace(0, 1, 17)
        q = np.tile(np.linspace(0, 1, 16), (4, 1))
        m = np.tile(
            p.H[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (1, 1, 1, 16),
        )
        posterior = np.zeros((17, 5))
        posterior[:, 0] = 1 - grid
        posterior[:, -1] = grid
        f = p.decide(q, posterior, m)
        expected = p.old.states(q, m, np.array([grid, grid]))[..., 6, :]
        np.testing.assert_array_equal(f["state"][..., 0, :], expected)
        with self.assertRaises(ValueError):
            p.decide(q, posterior * 0, m)

    def test_rule_against_posterior_grid(self):
        # Include zero-mass endpoints and both analytic decision boundaries.
        for c in np.unique(np.r_[np.linspace(0, 1, 101), 0.375]):
            q = np.unique(np.r_[np.linspace(0, 1, 1001), 5 / (13 - 8 * c)])
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                r, s = np.full_like(q, a), np.full_like(q, b)
                posterior = p.old.posterior(q, 0, r, s, c)
                decision = posterior @ (p.H == 1) < 0.5 - p.EPS
                np.testing.assert_array_equal(p.switch(q, c, r, s), decision)
