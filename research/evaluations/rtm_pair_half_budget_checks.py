"""Test counterfactual balancing, ties and work conservation."""

import unittest

import numpy as np
import rtm_pair_half_budget as budget


class Half(unittest.TestCase):
    def test_schedule(self):
        for assignment in budget.schedules().values():
            self.assertEqual(assignment.shape, (4, 4, 8))
            for i in range(4):
                np.testing.assert_array_equal((assignment == i).sum(1), np.ones((4, 8)))
                np.testing.assert_array_equal((assignment == i).sum(2), np.full((4, 4), 2))

    def test_boundary(self):
        assignment = budget.schedules()[827]
        values = np.broadcast_to(np.array([0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])[None, :, None], (4, 8, 4)).reshape(
            32, 4
        )
        a = budget.allocate(values, assignment).reshape(4, 8, 4)
        np.testing.assert_allclose(a[:, :2], 0)
        np.testing.assert_allclose(a[:, 2:5], 1 / 3)
        np.testing.assert_allclose(a[:, 5:], 1)
        np.testing.assert_allclose(budget.allocate(values * 0, assignment), 0.5)

    def test_no_cross_block(self):
        x = np.arange(128).reshape(32, 4)
        a = budget.schedules()[829]
        old = budget.allocate(x, a)
        x[:8] *= -1
        new = budget.allocate(x, a)
        np.testing.assert_array_equal(new[8:], old[8:])
        np.testing.assert_array_equal(new[:8], 1 - old[:8])
