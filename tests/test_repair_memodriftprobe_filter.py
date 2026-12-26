"""Independent synthetic checks of R8110's probe budget and Bayesian forecasts."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_memodriftprobe_filter import _active, _map, simulate


def transition():
    """Enumerate a stochastic matrix in (state, cause) order."""
    out = np.zeros((16, 16))
    for state, cause, next_cause, mask in product(range(4), repeat=4):
        cause_mass = (29 if cause == next_cause else 1) / 32
        mask_mass = (13 if mask == next_cause else 1) / 16
        out[4 * state + cause, 4 * (state ^ mask) + next_cause] += (
            cause_mass * mask_mass
        )
    return out


class TestDriftProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.initial = np.arange(128) % 4
        cls.replies = np.random.default_rng(9137).integers(2, size=(128, 24, 2))
        cls.calls = {}

        def query(j, t, indices):
            if (j, t) in cls.calls:
                raise AssertionError("Duplicate call")
            if indices.shape != (128,) or not np.isin(indices, (0, 1)).all():
                raise AssertionError("Expected exactly one selection per stream")
            cls.calls[j, t] = indices.copy()
            return cls.replies[np.arange(128), t, indices]

        cls.x = simulate(cls.initial, query)

    def test_budget_and_first_tick(self):
        x = self.x
        self.assertEqual(set(self.calls), set(product(range(2), range(24))))
        for (j, t), selection in self.calls.items():
            np.testing.assert_array_equal(x["choice"][j, :, t], selection)
            np.testing.assert_array_equal(
                x["obs"][j, :, t], self.replies[np.arange(128), t, selection]
            )
            if j == 0:
                np.testing.assert_array_equal(selection, t % 2)
        np.testing.assert_array_equal(x["choice"][:, :, 0], 0)
        np.testing.assert_array_equal(x["prior"][:, :, 0], 1 / 4)
        np.testing.assert_array_equal(x["value"][:, :, 0], 7 / 16)
        np.testing.assert_array_equal(x["paths"][:, :, 0, 2], 0)
        np.testing.assert_array_equal(x["paths"][:, :, 0, 3], 2 * x["obs"][:, :, 0])
        self.assertTrue((x["choice"][0] != x["choice"][1]).any())

    def test_independent_transition_and_decisions(self):
        x = self.x
        trans = transition()
        np.testing.assert_array_equal(trans.sum(1), 1.0)
        mass = np.repeat(np.eye(4)[self.initial], 4, axis=1) / 4
        for j in (0, 1):
            joint = mass.copy()
            latest = self.initial.copy()
            for t in range(24):
                joint = joint @ trans
                prior = joint.reshape(128, 4, 4).sum(2)
                np.testing.assert_allclose(
                    prior, x["prior"][j, :, t], rtol=0, atol=1e-14
                )
                v = np.zeros((128, 2))
                for arm, bit in enumerate((2, 1)):
                    for outcome in (0, 1):
                        likelihood = (
                            np.where(((np.arange(4) & bit) > 0) == outcome, 7.0, 1.0)
                            / 8
                        )
                        scores = prior * likelihood
                        prob = scores.sum(1)
                        posterior = scores / prob[:, None]
                        v[:, arm] += prob * posterior.max(1)
                np.testing.assert_allclose(x["value"][j, :, t], v, rtol=0, atol=1e-14)
                choice = np.full(128, t % 2)
                if j:
                    better = v[:, 1 - t % 2] - v[:, t % 2] > 1e-12
                    choice[better] = 1 - t % 2
                np.testing.assert_array_equal(x["choice"][j, :, t], choice)
                obs = self.replies[np.arange(128), t, choice]
                bit = 2 - choice
                latest = latest - (latest & bit) + obs * bit
                match = ((np.arange(16) // 4 & bit[:, None]) > 0) == obs[:, None]
                joint *= np.where(match, 7.0, 1.0)
                joint /= joint.sum(1, keepdims=True)
                posterior = joint.reshape(128, 4, 4).sum(2)
                np.testing.assert_allclose(
                    posterior, x["posterior"][j, :, t], rtol=0, atol=1e-14
                )

                def best(p):
                    return (p >= p.max(1, keepdims=True) - 1e-12).argmax(1)

                expected = np.column_stack(
                    (self.initial, latest, best(prior), best(posterior))
                )
                np.testing.assert_array_equal(x["paths"][j, :, t], expected)

    def test_tie_tolerance(self):
        v = np.array(
            [
                [0.5, 0.5 + 5e-13],
                [0.5, 0.5 + 2e-12],
                [0.5 + 5e-13, 0.5],
                [0.5 + 2e-12, 0.5],
            ]
        )
        np.testing.assert_array_equal(_active(v, 0), [0, 1, 0, 0])
        np.testing.assert_array_equal(_active(v, 1), [1, 1, 1, 0])
        np.testing.assert_array_equal(_map(v), [0, 1, 0, 0])

    def test_reject_bad_states_and_replies(self):
        with self.assertRaises(ValueError):
            simulate(np.full(128, 4), None)
        for bad in (np.zeros((128, 2), int), np.full(128, -1), np.ones(128, float)):
            with self.assertRaises(ValueError):
                simulate(self.initial, lambda j, t, i, bad=bad: bad)
