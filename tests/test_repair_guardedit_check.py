"""Synthetic checks on calibration support and marginal edits for R7200."""

import unittest

import numpy as np
from rtm_repair_guardedit_check import rebuild

_H = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _reference(q, c, v, r, s):
    """Enumerate the latent events, including independent and copied errors."""
    mass = np.zeros(4)
    for h, b, t, common in np.ndindex(4, 2, 2, 2):
        truth = _H[h]
        if (
            truth[v] * (-1) ** b != r
            or truth[1 - v] * (-1) ** (b if common else t) != s
        ):
            continue
        prior = (7 * q, q, 1 - q, 1 - q)[h]
        mass[h] += prior * (0.8, 0.2)[b] * (0.8, 0.2)[t] * (1 - c, c)[common]
    return np.average(np.array(_H) > 0, axis=0, weights=mass) < 0.5 - 1e-12


class GuardEditCheck(unittest.TestCase):
    def setUp(self):
        self.q = np.full((4, 16), 0.5)
        self.posterior = np.zeros((17, 5))
        self.posterior[:, 0] = 1

    def test_disjoint_calibration_and_response_evidence(self):
        rng = np.random.default_rng(7200)
        self.q[:] = rng.uniform(0.01, 0.99, self.q.shape)
        self.posterior[:] = rng.dirichlet(np.ones(5), size=17)
        result = rebuild(self.q, self.posterior)
        self.assertEqual(result.dtype, np.int8)
        self.assertEqual(result.shape, (17, 4, 2, 2, 2, 3, 16))
        for w, v, b, t in np.ndindex(4, 2, 2, 2):
            r = _H[w][v] * (-1) ** b
            s = _H[w][1 - v] * (-1) ** t
            for slot in (1, 8, 15):
                q = self.q[w, slot]
                votes = [_reference(q, j / 4, v, r, s) for j in range(5)]
                for k in (0, 5, 16):
                    probabilities = self.posterior[k]
                    c = sum(j * p / 4 for j, p in enumerate(probabilities))
                    baseline = _reference(q, c, v, r, s)
                    for policy, limit in enumerate((0, 0.75, 0.9)):
                        target = []
                        for i, sign in enumerate(_H[w]):
                            support = sum(
                                p
                                for p, row in zip(probabilities, votes, strict=True)
                                if row[i]
                            )
                            target.append(
                                -sign
                                if baseline[i] and support >= limit - 1e-12
                                else sign
                            )
                        self.assertEqual(
                            result[k, w, v, b, t, policy, slot], _H.index(tuple(target))
                        )

    def test_inclusive_support_and_tolerance(self):
        # With q=.5 and responses (+,-), only the second label flips
        # when c exceeds 3/8. Put all mass at the extremes of c.
        for limit, policy in ((0.75, 1), (0.90, 2)):
            for offset, expected in ((0, 3), (-0.5e-12, 3), (-2e-12, 0)):
                self.posterior[:, 4] = limit + offset
                self.posterior[:, 0] = 1 - self.posterior[:, 4]
                state = rebuild(self.q, self.posterior)
                np.testing.assert_array_equal(state[:, 0, 0, 0, 1, 0, :], 3)
                np.testing.assert_array_equal(state[:, 0, 0, 0, 1, policy, :], expected)

    def test_guard_cannot_introduce_edits_and_ties_keep(self):
        # For (-,-) both signs flip at c<3/8. Here c=.4375 in the
        # mean model despite 75% support for changing the pair.
        self.posterior[:] = [0, 0.75, 0, 0, 0.25]
        state = rebuild(self.q, self.posterior)
        np.testing.assert_array_equal(state[:, 0, 0, 1, 1], 0)
        self.posterior[:] = [0, 0.5, 0.5, 0, 0]
        state = rebuild(self.q, self.posterior)
        np.testing.assert_array_equal(state[:, 0, 0, 1, 1], 0)
        np.testing.assert_array_equal(state[:, 0, 0, 0, 1], 0)

    def test_saturated_probabilities_and_perfect_copy(self):
        self.q[:, :8] = 1
        self.q[:, 8:] = 0
        self.posterior[:] = [0, 0, 0, 0, 1]
        state = rebuild(self.q, self.posterior)
        np.testing.assert_array_equal(
            state[:, :, :, :, :, :, :8], state[:, :, :, :, :, :, 8:]
        )
        np.testing.assert_array_equal(state[..., 0, :], state[..., 1, :])
        np.testing.assert_array_equal(state[..., 0, :], state[..., 2, :])
        np.testing.assert_array_equal(state[:, 0, 0, 0, 1], 3)
        np.testing.assert_array_equal(state[:, 1, 0, 0, 0], 1)

    def test_invalid_inputs(self):
        for q, p in (
            (self.q.T, self.posterior),
            (self.q, self.posterior[:-1]),
            (self.q, self.posterior * 0.9),
            (self.q - 1, self.posterior),
            (self.q, np.full((17, 5), np.nan)),
        ):
            with self.assertRaises(ValueError):
                rebuild(q, p)
