"""Synthetic checks for the independent retake reader."""

import unittest

import numpy as np
from rtm_repair_retake_check import replay


class RetakeCheck(unittest.TestCase):
    def setUp(self):
        self.slot = np.arange(128)[::-1] % 16
        self.state = np.zeros((17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.prob = np.full((*self.state.shape, 4), 0.25)
        self.votes = np.zeros((2, 17, 4, 2, 2, 2, 128, 310), dtype=np.int8)

    def run_replay(self):
        return replay(self.slot, self.prob, self.state, self.votes)

    def test_four_decisions_and_paired_controls(self):
        # Commit to 3 whether the initial orientation was 3 or 0.
        self.state.fill(3)
        self.prob[..., 14, :] = [0.1, 0.1, 0, 0.8]
        self.votes[..., 0] = 1
        self.votes[..., 4] = -1
        direct = np.random.default_rng(7267).integers(-1, 2, 81, dtype=np.int8)
        self.votes[..., 5:86] = direct
        self.votes[..., 229:] = -direct
        self.votes[1] *= -1
        gate, out = self.run_replay()
        self.assertEqual(gate.shape, self.state.shape)
        self.assertEqual(gate.dtype, bool)
        self.assertEqual(out.shape, (*self.votes.shape[:-1], 84))
        self.assertEqual(out.dtype, np.int8)
        for start, ticket, expected in (
            (3, 0, [1, 1, 1]),
            (3, 1, [-1, 1, -1]),
            (0, 0, [-1, -1, 1]),
            (0, 1, [-1, -1, -1]),
        ):
            chosen = gate[:, start, ..., self.slot[ticket]]
            self.assertTrue((chosen == (expected[0] == 1)).all())
            row = out[0, :, start, ..., ticket, :]
            self.assertTrue((row[..., :3] == expected).all())
            self.assertTrue((row[..., 3:] == expected[0] * direct).all())
        np.testing.assert_array_equal(out[1], -out[0])

    def test_committed_mass_and_strict_cutoff(self):
        cutoff = 0.75 - 1e-12
        for i, c in enumerate([np.nextafter(cutoff, 0.0), cutoff, 0.75, 0.1]):
            self.prob[i, ..., :] = [c, 1 - c, 0, 0]
        gate, out = self.run_replay()
        np.testing.assert_array_equal(
            gate[:4, 0, 1, 1, 1, 0], [True, False, False, True]
        )
        self.assertFalse(gate[:, 1:].any())
        self.assertFalse(out.any())

    def test_invalid_inputs(self):
        for a, bad in (
            (self.slot, 16),
            (self.state, -1),
            (self.prob, np.nan),
            (self.prob, 0.4),
            (self.votes, -2),
        ):
            x = a.flat[0]
            a.flat[0] = bad
            with self.assertRaises(ValueError):
                self.run_replay()
            a.flat[0] = x
        with self.assertRaises(ValueError):
            replay(self.slot, self.prob, self.state, self.votes[..., :-1])
