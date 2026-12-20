"""Synthetic R6072 streams with known decisions and endpoint outcomes."""

import unittest

import numpy as np
from rtm_trace_return_check import verify


class TestTraceReturnCheck(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((4, 256, 24, 8), dtype=np.int8)
        self.choice = np.zeros((2, 9, 4, 256, 8), dtype=bool)
        self.choice[:, 0, 1, :, 1:] = True

    def costs(self):
        # Reference counts by direction, independent of sequential replay.
        x = self.state[:, :, -8:]
        ab = x == 1
        ba = x == 2
        first = (ab | ba).argmax(axis=-1)
        starts_ab = np.take_along_axis(ab, first[..., None], axis=-1)[..., 0]
        opposite = np.where(starts_ab, ba.sum(axis=-1), ab.sum(axis=-1))
        separate = 8 - (ab | ba).sum(axis=-1)
        return np.where(self.choice, opposite + 0.65, separate).mean(axis=-1)

    def test_response_and_comparator_are_both_required(self):
        np.testing.assert_array_equal(
            verify(self.state, self.choice, self.costs()), [True, True]
        )
        self.choice[0, 0, 1, :, 2:] = False
        self.choice[1, 1, 1] = self.choice[1, 0, 1]
        np.testing.assert_array_equal(
            verify(self.state, self.choice, self.costs()), [False, False]
        )

    def test_first_failure_and_other_world_injury(self):
        self.state[:, :, :16] = 1
        self.state[2, :, 17:] = [0, 3, 2, 1, 1, 1, 2, 1]
        self.state[3, :, 17:] = [3, 1, 2, 2, 2, 2, 2, 1]
        self.choice[0, 0, 2, :, 1:] = True
        self.choice[1, 8, 3, :, 1:] = True
        cost = self.costs()
        self.assertAlmostEqual(cost[0, 0, 2, 0], (8 + 7 * 4.65) / 8)
        self.assertAlmostEqual(cost[1, 8, 3, 0], (8 + 7 * 5.65) / 8)
        np.testing.assert_array_equal(
            verify(self.state, self.choice, cost), [False, True]
        )

    def test_paired_uncertainty_can_block_a_positive_mean(self):
        self.state[1, 133:, 17:] = [1, 2, 2, 2, 2, 2, 2, 2]
        cost = self.costs()
        self.assertGreater((cost[0, 1, 1] - cost[0, 0, 1]).mean(), 0.05)
        self.assertFalse(verify(self.state, self.choice, cost).any())

    def test_initial_decision_and_full_cost_table_checked(self):
        cost = self.costs()
        cost[1, 8, 3, 255] += 5e-13
        verify(self.state, self.choice, cost)
        cost[1, 8, 3, 255] += 1e-12
        with self.assertRaisesRegex(ValueError, "replay"):
            verify(self.state, self.choice, cost)
        self.choice[1, 8, 3, 255, 0] = True
        with self.assertRaisesRegex(ValueError, "group 17"):
            verify(self.state, self.choice, self.costs())
