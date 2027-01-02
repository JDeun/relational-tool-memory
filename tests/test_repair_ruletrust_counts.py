"""R7350. Synthetic checks for omitted slots and dependent inspection writes."""

import math
import unittest

import numpy as np
from rtm_repair_ruletrust_counts import reduce_votes


class RuleTrustCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7350)
        idx = np.array(list(np.ndindex(8, 2, 2, 4)))[:, :3]
        self.index = rng.permutation(idx)
        self.target = 1 - 2 * self.index[:, 2]
        self.raw = np.zeros((2, 4, 2, 128, 251), np.int8)
        self.bins = rng.permutation([(a, b) for a in range(16) for b in range(16 - a)])
        self.category = np.full((16, 4, 2), 3, np.int8)
        self.state = np.broadcast_to(
            np.arange(4)[None, :, None, None, None], (16, 4, 2, 136, 4)
        ).copy()
        self.f = {"category": self.category, "bins": self.bins, "state": self.state}
        self.env = [
            (p, e) for p in (0.25, 0.50, 0.70, 0.95) for e in (0.05, 0.20, 0.35)
        ]

    def test_unchanged_and_half_credit(self):
        self.raw[0, ..., 0] = -self.target
        self.raw[0, 0, 0, :, 0] = self.target
        self.raw[1, ..., 0] = -self.target
        self.raw[1, 2, 1, :, 0] = self.target
        result = reduce_votes(self.index, self.raw, self.f)
        groups = result["groups"]
        self.assertEqual(groups.shape, (2, 12, 8, 4, 251))
        self.assertEqual(result["mix"].shape, (12, 16, 2, 4, 4))
        self.assertEqual(result["law"].shape, (12, 16, 136))
        np.testing.assert_allclose(groups[..., 1:], 0.5)
        np.testing.assert_allclose(result["mix"].sum((2, 3)), 1)
        np.testing.assert_allclose(result["law"].sum(-1), 1)
        for i, (p, e) in enumerate(self.env):
            np.testing.assert_allclose(groups[0, i, ..., 0], p * (1 - e))
            np.testing.assert_allclose(groups[1, i, ..., 0], (1 - p) * e / 3)

    def test_identical_peer_multinomial(self):
        # Both signs disagree for a swapped clean or an unswapped reversed
        # orientation. Either single-sign error always produces a split.
        self.category[:] = [[0, 1], [1, 0], [2, 2], [2, 2]]
        law = reduce_votes(self.index, self.raw, self.f)["law"]
        for i, (p, e) in enumerate(self.env):
            w = (1 - p) / 3
            same, both, split = p * (1 - e) + w * e, p * e + w * (1 - e), 2 * w
            expected = np.array(
                [
                    math.comb(15, int(a))
                    * math.comb(15 - int(a), int(b))
                    * both**a
                    * split**b
                    * same ** (15 - a - b)
                    for a, b in self.bins
                ]
            )
            np.testing.assert_allclose(
                law[i], np.tile(expected, (16, 1)), rtol=0, atol=1e-14
            )

    def test_heterogeneous_slots_and_self_exclusion(self):
        # Slot zero emits a double disagreement on swaps. Slot one emits
        # a split on damaged histories. Others carry no directional evidence.
        self.category[0, :, 0] = 0
        self.category[0, :, 1] = 1
        self.category[1, 1:, :] = 2
        self.state[..., 0] = self.bins[:, 0] > 0
        self.state[..., 1] = self.bins[:, 1] > 0
        self.raw[0, ..., 3] = -self.target
        self.raw[0, 1, :, :, 3] = self.target
        result = reduce_votes(self.index, self.raw, self.f)
        for i, (p, e) in enumerate(self.env):
            for s in range(16):
                prob_a = 0 if s == 0 else e
                prob_b = 0 if s == 1 else 1 - p
                expected = np.zeros(len(self.bins))
                for a, b in np.ndindex(2, 2):
                    hit = (self.bins == (a, b)).all(1)
                    expected[hit] = (prob_a if a else 1 - prob_a) * (
                        prob_b if b else 1 - prob_b
                    )
                np.testing.assert_allclose(result["law"][i, s], expected, atol=1e-14)
            for policy, gain in enumerate((e, 1 - p)):
                groups = result["groups"][0, i, :, policy, 3]
                np.testing.assert_allclose(groups, [gain / 2] + [gain] * 7)

    def test_single_swap_is_used_for_both_correction_and_vote(self):
        self.state[:, :, :, :, 2] = np.arange(2)[None, None, :, None]
        for h, b in np.ndindex(4, 2):
            self.raw[0, h, b, :, 17] = self.target if h == b else -self.target
        result = reduce_votes(self.index, self.raw, self.f)
        np.testing.assert_allclose(result["groups"][0, :, :, 2, 17], 1)
        np.testing.assert_allclose(result["mix"][:, :, 0, 1, 2], 0)
        np.testing.assert_allclose(result["mix"][:, :, 1, 0, 2], 0)
        for i, (p, e) in enumerate(self.env):
            np.testing.assert_allclose(
                result["groups"][0, i, :, 3, 17], p * (1 - e) + (1 - p) * e / 3
            )

    def test_invalid(self):
        for field in self.f:
            invalid = self.f[field].copy()
            invalid.flat[0] = 99
            with self.assertRaises(ValueError):
                reduce_votes(self.index, self.raw, {**self.f, field: invalid})
        bad = self.bins.copy()
        bad[0] = bad[1]
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, {**self.f, "bins": bad})
        self.raw.flat[0] = 2
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.raw, self.f)
