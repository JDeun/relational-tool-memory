"""R7320. Closed-form synthetic checks for orientation-conditional counts."""

import unittest

import numpy as np
from rtm_repair_breakpoint_counts import reduce_votes


class BreakpointCounts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7320)
        slots = np.repeat(np.arange(16), 8)
        self.slot = np.stack([rng.permutation(slots) for _ in range(7)])
        answer = rng.integers(2, size=(7, 128))
        self.index = np.stack((self.slot // 2, self.slot % 2, answer), axis=-1)
        self.correct = (1 - 2 * answer)[:, None, None, :, None]
        shape = (7, 17, 4, 2, 2, 2, 16)
        self.f = {
            "raw": np.zeros((7, 2, 4, 128, 85), np.int8),
            "state": np.zeros(shape, np.int8),
            "calls": np.zeros(shape, np.int8),
        }
        self.mass = np.zeros((5, 5, 17))
        self.mass[..., 16] = 1
        self.mass[0] = np.eye(5, 17)

    def test_untouched_receipts_keep_unit_mass_per_orientation(self):
        self.f["state"][:] = np.arange(4)[:, None, None, None, None]
        code = np.array([1, -1, 0, 1])[None, None, :, None, None]
        self.f["raw"][:] = self.correct * code
        result = reduce_votes(self.index, self.f, self.mass)
        scores = result["accuracy"]
        self.assertEqual(scores.shape, (7, 4, 2, 2, 85))
        for w, expected in enumerate((1, 0, 0.5, 1)):
            np.testing.assert_allclose(scores[:, w], expected)
        self.assertEqual(result["cost"].shape, (7, 4))
        np.testing.assert_array_equal(result["cost"], 32)
        np.testing.assert_allclose(result["repaired"], np.eye(4)[[0] * 7])

    def test_error_pairs_and_first_history_choice(self):
        self.f["calls"].fill(2)
        self.f["raw"][:] = -self.correct
        self.f["raw"][:, :, :1] = self.correct
        for w, b, t in np.ndindex(4, 2, 2):
            self.f["state"][:, :, w, 0, b, t] = w ^ (2 * b + t)
            self.f["state"][:, :, w, 1, b, t] = w
        result = reduce_votes(self.index, self.f, self.mass)
        # At mean persistence 1/2 the two error indicators have joint
        # probabilities .72, .08, .08, .12. Only input zero applies them.
        expected = np.tile([0.86, 0.04, 0.04, 0.06], (7, 1))
        np.testing.assert_allclose(result["repaired"], expected)
        np.testing.assert_allclose(result["accuracy"][:, :, 1, 0, 0], expected)
        np.testing.assert_allclose(result["cost"], 64)

    def test_calibration_count_stays_coupled_to_repeat_rate(self):
        self.f["state"].fill(3)
        self.f["calls"].fill(1)
        self.f["calls"][:, 3, :, 0] = 2
        for b in (0, 1):
            self.f["state"][:, 3, :, 0, b, b] = 0
        result = reduce_votes(self.index, self.f, self.mass)
        # Count three occurs only at persistence 3/4. Equal errors then
        # have probability .75 + .25 * (.8**2 + .2**2) = .92.
        np.testing.assert_allclose(result["repaired"], 0.92 / 10)
        np.testing.assert_allclose(result["cost"], 32 + 16 + 16 / 10)
        np.testing.assert_allclose(result["accuracy"], 0.5)

    def test_slot_routing_with_shuffled_tickets_and_distinct_models(self):
        final = (np.arange(7)[:, None] + np.arange(16)) % 4
        self.f["state"][:] = final[:, None, None, None, None, None, :]
        self.f["calls"][:] = np.array([1, 2, 1, 2])[:, None, None, None, None]
        expected = np.take_along_axis(final, self.slot, axis=1)
        match = np.arange(4)[:, None] == expected[:, None]
        self.f["raw"][:, 0, :, :, 84] = (
            np.where(match, 1, -1) * self.correct[:, 0, :, :, 0]
        )
        self.f["raw"][:, 1] = -self.f["raw"][:, 0]
        result = reduce_votes(self.index, self.f, self.mass)
        scores = result["accuracy"]
        np.testing.assert_allclose(scores[..., :84], 0.5)
        np.testing.assert_allclose(scores[:, :, 0, 0, 84], 0.25)
        np.testing.assert_allclose(scores[:, :, 0, 1, 84], 0.75)
        np.testing.assert_allclose(scores[:, :, 1, 0, 84], 1)
        np.testing.assert_allclose(scores[:, :, 1, 1, 84], 0)
        np.testing.assert_allclose(result["cost"], np.tile([48, 64, 48, 64], (7, 1)))
        np.testing.assert_allclose(result["repaired"], 0.25)

    def test_invalid_inputs(self):
        for key, value in (("state", 4), ("calls", 3), ("raw", 2)):
            bad = self.f[key].copy()
            bad.flat[0] = value
            with self.assertRaises(ValueError):
                reduce_votes(self.index, {**self.f, key: bad}, self.mass)
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.f, self.mass * 2)
        self.index[0, 0, 1] ^= 1
        with self.assertRaises(ValueError):
            reduce_votes(self.index, self.f, self.mass)
