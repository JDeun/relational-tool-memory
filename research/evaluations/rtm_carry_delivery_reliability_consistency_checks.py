"""Check the direction constraint against exhaustive actions on small groups."""

import itertools
import unittest

import numpy as np
import rtm_carry_delivery_reliability_consistency as study


class ConsistencyChecks(unittest.TestCase):
    def test_shared_decision(self):
        ids = np.array([1, 2, 1, 2, 1])
        gains = np.array(
            [
                [1.0, -0.5, -1.0, -0.8, 0.4],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [-0.7, 0.7, 0.8, 0.6, -0.5],
            ]
        )
        shared, direction = study.grouped(ids, gains)
        grid = []
        gated = []
        for choice in itertools.product(range(3), repeat=2):
            values = gains[np.array(choice)[ids - 1], np.arange(len(ids))]
            grid.append(sum(values))
            for gates in itertools.product((0, 1), repeat=len(ids)):
                gated.append(values @ gates)
        self.assertAlmostEqual(max(grid), shared)
        self.assertAlmostEqual(max(gated), direction)
        self.assertGreater(direction, shared)

    def test_new_check_releases_direction(self):
        slot = np.ones((1, 1, 4), int)
        state = np.broadcast_to([0.5, 0.0, 1.0], (*slot.shape, 3))
        keep = np.full(slot.shape, 0.5)
        y = np.array([[[0, 0, 1, 1]]])
        row = study.panel(
            slot, state, keep, np.array([[0]]), y, np.array([[0, 2]]), np.array([1.0])
        )
        self.assertAlmostEqual(row["fixedGrid"], 0.0)
        self.assertAlmostEqual(row["correctDirection"], row["free"] / 2)
        self.assertAlmostEqual(row["fixedDirection"], row["free"] / 2)
        self.assertAlmostEqual(row["checkGrid"], row["free"])
        self.assertAlmostEqual(row["checkDirection"], row["free"])
