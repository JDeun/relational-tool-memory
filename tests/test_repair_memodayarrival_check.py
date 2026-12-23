"""Synthetic queues with known service durations and off-grid crossings."""

import unittest

import numpy as np
from rtm_repair_memodayarrival_check import check


def _queue(steps, batch, gaps):
    result = np.empty((len(gaps), 2, 2, 6, 64, 4))
    for i, gap in enumerate(gaps):
        finish = 0.0
        for j in range(4):
            finish = np.maximum(finish, gap * j) + steps[..., j]
            result[i, :, 0, ..., j] = finish - gap * j
            result[i, :, 1, ..., j] = 3 * gap + batch - gap * j
    return result


class ArrivalCheckTest(unittest.TestCase):
    def setUp(self):
        self.steps = np.ones((2, 6, 64, 4))
        self.batch = np.ones((2, 6, 64))
        self.gaps = np.array([0.0, 0.25, 1.0, 2.0, 20.0])
        self.cuts = np.full((2, 6), 0.5)

    def check_panel(self):
        latency = _queue(self.steps, self.batch, self.gaps)
        return check(self.steps, self.batch, self.gaps, latency, self.cuts)

    def test_interior_zero_and_exact_kink(self):
        # For unit steps the serial mean starts at 2.5 and falls with slope
        # -1.5 up to gap 1. An equal or slower batch at zero has cutoff 0.
        self.batch[0, 0] = 2.5
        self.batch[0, 1] = 3.0
        self.cuts[0, :2] = 0
        # A long last order puts the crossing exactly on the first kink.
        self.steps[1, 5] = [1, 1, 1, 9]
        self.batch[1, 5] = 1.5
        self.cuts[1, 5] = 1
        np.testing.assert_array_equal(self.check_panel(), self.cuts)

    def test_multiple_pieces_and_policy_weighting(self):
        # Between gaps 1 and 3 the long queue has mean 4.75 - 0.75*d.
        self.steps[0, 3] = [1, 5, 1, 1]
        self.batch[0, 3] = 1.25
        self.cuts[0, 3] = 14 / 9
        # Half the policies are idle between orders at the crossing.
        self.steps[1, 2, ::2] = [1, 5, 1, 1]
        self.batch[1, 2, ::2] = 1.0
        self.batch[1, 2, 1::2] = 0.25
        self.cuts[1, 2] = 1.2
        np.testing.assert_allclose(self.check_panel(), self.cuts)

    def test_random_crossings_derived_from_independent_queue(self):
        rng = np.random.default_rng(523)
        self.steps[:] = rng.uniform(0, 6, self.steps.shape)
        self.cuts[:] = rng.uniform(0.1, 1.8, self.cuts.shape)
        for i, j in np.ndindex(2, 6):
            gap = self.cuts[i, j]
            times = _queue(self.steps, self.batch, [gap])
            self.batch[i, j] = times[0, i, 0, j].mean() - 1.5 * gap
        # No root is within this sample grid.
        self.gaps = np.array([15.0, 9.0])
        np.testing.assert_allclose(self.check_panel(), self.cuts, atol=1e-12)

    def test_altered_latency_or_cut_rejected(self):
        for mode in (0, 1):
            times = _queue(self.steps, self.batch, self.gaps)
            times[3, 1, mode, 4, 62, 2] += 0.1
            with self.assertRaises(AssertionError):
                check(self.steps, self.batch, self.gaps, times, self.cuts)
        self.cuts[1, 3] = 0.51
        with self.assertRaises(AssertionError):
            self.check_panel()

    def test_bad_input_rejected(self):
        self.steps[0, 0, 0, 0] = -1
        with self.assertRaises(ValueError):
            self.check_panel()
        self.steps[0, 0, 0, 0] = 1
        self.cuts[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.check_panel()
