"""R7380. Synthetic controls for probe repetition and indistinguishable histories."""

import unittest

import numpy as np
from rtm_repair_forwardsource_counts import _first, counts


class ForwardSourceCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7380)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2)), 8, axis=0))
        first = rng.choice([-1, 1], size=128)
        self.truth = np.stack((first, -first))
        self.raw = np.zeros((2, 4, 2, 128, 252), np.int8)

    def tally(self):
        return counts(self.index, self.truth, self.raw)

    def test_same_observed_law_different_hidden_worlds(self):
        joint = _first()
        law = joint.sum(1)
        self.assertFalse(np.array_equal(joint[0], joint[1]))
        np.testing.assert_array_equal(law[0], law[1])
        match = 0.75 * 0.635 / 2
        miss = 0.75 * 0.365 / 2
        np.testing.assert_allclose(
            law[0], [[match, miss], [miss, match], [1 / 16, 1 / 16], [1 / 16, 1 / 16]]
        )

    def test_binomial_tail_for_six_or_seven_matches(self):
        result = self.tally()
        self.assertEqual(result["source"].shape, (3, 2))
        self.assertEqual(result["groups"].shape, (2, 3, 2, 8, 6))
        np.testing.assert_allclose(result["groups"], 0.5)
        # Six or seven agreements favor the reliable probe hypothesis.
        for i, copy in enumerate((0, 0.5, 1)):
            rate = copy + (1 - copy) * np.array([0.545, 0.905])
            expected = 7 * rate**6 * (1 - rate) + rate**7
            np.testing.assert_allclose(
                result["source"][i], expected, rtol=0, atol=1e-12
            )

    def test_rule_readout_and_split_records(self):
        for w in (0, 1):
            self.raw[0, w, 0, :, 3] = self.truth[w]
            self.raw[1, w, 0, :, 3] = -self.truth[w]
            self.raw[:, :, w, :, 251] = self.truth[w]
        # Even a deterministic inactive prediction is at chance across worlds.
        self.raw[..., 0] = self.truth[0]
        result = self.tally()
        for e, (p, q) in enumerate(((0.95, 0.65), (0.65, 0.95))):
            keep = 0.75 * p + 0.25 * q
            for c, r in enumerate(result["source"][:, e]):
                inferred = keep * (1 - r) + q * r
                expected = np.array([keep, q, (keep + q) / 2, inferred, inferred, 0.5])
                scores = result["groups"][:, c, e]
                np.testing.assert_allclose(scores[0], np.tile(expected, (8, 1)))
                np.testing.assert_allclose(scores[1, :, :4], 1 - scores[0, :, :4])
                np.testing.assert_allclose(scores[1, :, 4:], scores[0, :, 4:])

    def test_shuffled_operations_and_corrected_state(self):
        for world in (0, 1):
            signs = self.truth[world]
            self.raw[:, world, 0, :, 3] = np.where(self.index[:, 0] == 6, signs, 0)
            self.raw[:, world, world, :, 251] = np.where(
                self.index[:, 0] == 3, signs, 0
            )
        g = self.tally()["groups"]
        np.testing.assert_allclose(g[:, :, :, 6, 3], g[:, :, :, 3, 4])
        np.testing.assert_allclose(g[:, :, :, 3, 3], 0.5)
        np.testing.assert_allclose(g[:, :, :, 6, 4], 0.5)
        np.testing.assert_allclose(g[:, 2, :, 6, 3], np.tile([0.65, 0.95], (2, 1)))

    def test_invalid_vote_and_inputs(self):
        with self.assertRaises(ValueError):
            counts(self.index, self.truth[0], self.raw)
        self.raw.flat[0] = 2
        with self.assertRaises(ValueError):
            self.tally()
