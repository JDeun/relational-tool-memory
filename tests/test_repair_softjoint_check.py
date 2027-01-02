"""R7167. Compare the expansion to explicit four-state averaging on synthetic data."""

import unittest

import numpy as np
from rtm_repair_softjoint_check import reconstruct

_WORLDS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def _expected(q, v, r, s):
    mass = []
    for h, prior in zip(_WORLDS, (7 * q, q, 1 - q, 1 - q), strict=True):
        e = h[v] != r
        f = h[1 - v] != s
        probability = (0.8, 0.2)[e] * (0.5 * (e == f) + 0.5 * (0.8, 0.2)[f])
        mass.append(prior * probability)
    joint = np.array(mass) / sum(mass)
    keep = joint @ (np.array(_WORLDS) > 0)
    hard = tuple(1 if p >= 0.5 - 1e-12 else -1 for p in keep)
    mode = np.eye(4)[_WORLDS.index(hard)]
    product = [np.prod(np.where(np.array(h) > 0, keep, 1 - keep)) for h in _WORLDS]
    return np.array([mode, product, joint])


class SoftJointCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7167)
        self.q = rng.uniform(size=(4, 16))
        self.q[:, :2] = [0, 1]
        self.matches = (
            np.array(_WORLDS)[:, :, None, None]
            * rng.choice([-1, 1], (4, 2, 1, 16))
            * np.array([1, -1])[None, None, :, None]
        )
        self.slots = rng.permutation(np.repeat(np.arange(16), 8))
        self.margins = rng.normal(size=(2, 4, 25, 128))

    def replay(self):
        return reconstruct(self.q, self.matches, self.margins, self.slots)

    def test_compare_direct_weighted_sums(self):
        belief, votes, error = self.replay()
        self.assertEqual(belief.shape, (4, 2, 2, 2, 3, 16, 4))
        self.assertEqual(votes.shape, (2, 4, 2, 2, 2, 3, 25, 128))
        self.assertEqual(votes.dtype, np.int8)
        self.assertEqual(error.shape, (2, 25))
        self.assertLess(error.max(), 1e-13)
        for w, v, b, t in np.ndindex(4, 2, 2, 2):
            expected = np.stack(
                [
                    _expected(
                        self.q[w, i],
                        v,
                        int(self.matches[w, v, b, i]),
                        int(self.matches[w, 1 - v, t, i]),
                    )
                    for i in range(16)
                ],
                axis=1,
            )
            np.testing.assert_allclose(belief[w, v, b, t], expected, atol=1e-15, rtol=0)
            original = np.array(_WORLDS[w])
            absolute = [_WORLDS.index(tuple(original * signs)) for signs in _WORLDS]
            score = np.einsum(
                "ith,mhrt->mirt", expected[:, self.slots], self.margins[:, absolute]
            )
            direct = np.where(abs(score) <= 1e-12, 0, np.sign(score))
            np.testing.assert_array_equal(votes[:, w, v, b, t], direct)

    def test_interaction_changes_decisions_and_flips_with_one_sign(self):
        self.q.fill(0.5)
        self.matches[:, :] = np.array([1, -1])[None, None, :, None]
        product = np.array([1, 1, -1, -1])[None, :, None]
        self.margins[:, :, 0] = product - 0.5
        self.margins[:, :, 1] = product + 0.5
        belief, votes, _ = self.replay()
        np.testing.assert_allclose(
            belief[0, 0, 1, 1, 2, 0], np.array([21, 18, 2, 2]) / 43
        )
        self.assertEqual(votes[0, 0, 0, 1, 1, :, 0, 0].tolist(), [1, -1, 1])
        self.assertEqual(votes[0, 2, 0, 1, 1, :, 1, 0].tolist(), [-1, 1, -1])

    def test_odd_scores_and_ties(self):
        self.margins[:, 1] = -self.margins[:, 0]
        self.margins[:, 3] = -self.margins[:, 2]
        self.margins[:, :, :4] = np.array([1e-12, -1e-12, 1.1e-12, -1.1e-12])[:, None]
        _, votes, error = self.replay()
        np.testing.assert_array_equal(votes[..., 1, 4:, :], votes[..., 2, 4:, :])
        self.assertLess(error.max(), 1e-13)
        for i, expected in enumerate((0, 0, 1, -1)):
            np.testing.assert_array_equal(votes[..., i, :], expected)

    def test_marginal_threshold(self):
        self.matches[:, :] = np.array([1, -1])[None, None, :, None]
        p = np.array([0.5, 0.5 - 5e-13, 0.5 - 2e-12])
        self.q[0, :3] = (21 * p - 3) / (11 + 5 * p)
        belief, _, _ = self.replay()
        np.testing.assert_array_equal(belief[0, 0, 1, 0, 0, :3].argmax(-1), [0, 0, 2])

    def test_invalid_inputs(self):
        for attr, value in (
            ("q", np.full((4, 16), np.nan)),
            ("q", self.q.T),
            ("matches", np.zeros_like(self.matches)),
            ("margins", self.margins[:, :, :24]),
            ("slots", self.slots.astype(float)),
            ("slots", self.slots + 1),
        ):
            with self.subTest(attr=attr):
                before = getattr(self, attr)
                setattr(self, attr, value)
                with self.assertRaises(ValueError):
                    self.replay()
                setattr(self, attr, before)
