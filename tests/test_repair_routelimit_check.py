"""Synthetic R7245 certificates checked against the full payoff table."""

import unittest

import numpy as np
from rtm_repair_routelimit_check import audit


class RouteLimitCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7245)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = rng.integers(-1, 2, (2, 4, 68, 128), dtype=np.int8)
        self.grid = rng.integers(-1, 2, (2, 4, 81, 128), dtype=np.int8)
        self.grid[:, :, 0] = self.bank[:, :, 13]
        self.state = rng.integers(0, 4, (17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.actions = rng.multinomial(1024, [0.2, 0.3, 0.5], size=(2, 4, 128))
        self.opponents = rng.multinomial(1025, np.full(82, 1 / 82), size=2)

    def report(self):
        return audit(
            self.index,
            self.bank,
            self.grid,
            self.state,
            self.mass,
            self.actions,
            self.opponents,
        )

    def test_explicit_payoff_matrix(self):
        result = self.report()
        self.assertEqual(set(result), {"lower", "upper", "oracle", "static"})
        for x in result.values():
            self.assertEqual(x.shape, (2,))
        # Enumerate all branches using their original scalar probabilities.
        p = np.zeros((4, 128))
        slots = self.index[:, :2] @ [2, 1]
        for j, k, w, v, b, t in np.ndindex(5, 17, 4, 2, 2, 2):
            c = j / 4
            prob = self.mass[0, j, k] / 10 * (0.7, 0.1, 0.1, 0.1)[w]
            prob *= (0.8, 0.2)[b] * ((1 - c) * (0.8, 0.2)[t] + c * (t == b))
            state = self.state[k, w, v, b, t, slots]
            p[state, np.arange(128)] += prob / 128
        direct = [*range(1, 23), *range(25, 44), *range(49, 149)]
        for m in range(2):
            votes = np.concatenate((self.bank[m], self.grid[m]), axis=1)
            hits = np.where(votes == 0, 0.5, votes == self.truth)
            fixed = max(np.sum(p * hits[:, r]) for r in direct)
            internal = hits[:, [13, 45, 46]].transpose(0, 2, 1)
            payoff = np.empty((4, 128, 3, 82))
            payoff[..., 0] = internal - fixed
            for j in range(81):
                for a, i in enumerate((0, j - j % 9, j)):
                    payoff[:, :, a, j + 1] = internal[:, :, a] - hits[:, 68 + i]
            expected = (payoff * self.actions[m, ..., None] / 1024).sum(2)
            upper = (payoff * self.opponents[m] / 1025).sum(-1).max(-1)
            self.assertAlmostEqual(
                result["lower"][m],
                (p[..., None] * expected).sum((0, 1)).min(),
                places=13,
            )
            self.assertAlmostEqual(result["upper"][m], (p * upper).sum(), places=13)
            self.assertAlmostEqual(
                result["oracle"][m], (p * internal.max(-1)).sum(), places=13
            )
            self.assertAlmostEqual(result["static"][m], fixed, places=13)

    def test_pure_mixtures_and_held_ties(self):
        self.bank.fill(0)
        self.grid.fill(0)
        self.bank[:, :, 46] = self.truth
        self.bank[:, :, 0] = self.truth
        self.actions.fill(0)
        self.actions[..., 2] = 1024
        self.opponents.fill(0)
        self.opponents[:, 0] = 1025
        result = self.report()
        for key, value in (
            ("lower", 0.5),
            ("upper", 0.5),
            ("oracle", 1),
            ("static", 0.5),
        ):
            np.testing.assert_allclose(result[key], value, atol=1e-14, rtol=0)
        self.bank[:, :, 67] = self.truth
        for key in ("lower", "upper"):
            np.testing.assert_allclose(self.report()[key], 0, atol=1e-14, rtol=0)

    def test_gain_opponent_outscores_every_fixed_rule(self):
        self.bank.fill(0)
        self.grid.fill(0)
        mask = self.index[:, 0] < 4
        self.actions.fill(0)
        self.actions[:, :, mask, 1] = 1024
        self.actions[:, :, ~mask, 2] = 1024
        self.grid[:, :, 9] = np.where(mask, self.truth, 0)
        self.grid[:, :, 17] = np.where(mask, 0, self.truth)
        self.opponents.fill(0)
        self.opponents[:, 18] = 1025
        result = self.report()
        # The given policy is beaten on every ticket. Bypass can tie this
        # pure gain opponent even though both fixed controls average 75%.
        np.testing.assert_allclose(result["static"], 0.75, atol=1e-14, rtol=0)
        np.testing.assert_allclose(result["lower"], -0.5, atol=1e-14, rtol=0)
        np.testing.assert_allclose(result["upper"], 0, atol=1e-14, rtol=0)

    def test_reject_invalid_or_infeasible_certificates(self):
        for name in ("actions", "opponents"):
            original = getattr(self, name)
            for bad in (original.astype(float), original[1:], original + 1):
                setattr(self, name, bad)
                with self.assertRaises(ValueError):
                    self.report()
            setattr(self, name, original)
            original.flat[1] += original.flat[0] + 1
            original.flat[0] = -1
            with self.assertRaises(ValueError):
                self.report()
            original.flat[0] = 0
            original.flat[1] -= 1
        self.mass[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.report()
