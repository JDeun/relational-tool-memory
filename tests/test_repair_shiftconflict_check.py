"""Synthetic path checks for R7263, including partial credit and damaged records."""

import unittest

import numpy as np
from rtm_repair_shiftconflict_check import recount


class ShiftConflictCheck(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7263)
        self.index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
        self.truth = 1 - 2 * self.index[:, 2]
        self.bank = np.zeros((2, 4, 395, 128), np.int8)
        self.state = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.mass = rng.dirichlet(np.ones(17), size=(5, 5))
        self.mode = np.zeros((2, 17, 4, 2, 2, 2, 128), np.int8)
        self.trigger = np.zeros_like(self.mode, dtype=bool)

    def result(self):
        return recount(
            self.index, self.bank, self.state, self.mass, self.mode, self.trigger
        )

    def test_original_per_model_and_matched_controls(self):
        self.bank[:, :, 13] = self.truth
        self.bank[:, :, 45] = -self.truth
        self.bank[:, :, 150] = self.truth
        self.bank[0, :, 86] = self.truth
        self.bank[1, :, 95] = -self.truth
        self.bank[0, :, 88] = -self.truth
        self.bank[1, :, 98] = self.truth
        self.bank[:, :, 68] = self.truth
        for mode, old, direct in ((0, 1, [1, 1]), (1, 0, [1, 0]), (2, 0.5, [0, 1])):
            self.mode.fill(mode)
            groups, changes = self.result()
            self.assertEqual(groups.shape, (8, 2, 248))
            self.assertEqual(changes.shape, (2, 2, 4))
            np.testing.assert_allclose(groups[..., :4], old)
            np.testing.assert_allclose(groups[..., 4], 1)
            for m in (0, 1):
                np.testing.assert_allclose(groups[:, m, 5:], direct[m])
            np.testing.assert_array_equal(changes, 0)

    def test_gains_losses_and_ties_are_unconditional(self):
        self.trigger.fill(True)
        self.state[..., 1::2] = 3
        self.bank[:, 0, 150] = self.truth
        self.bank[:, 3, 150] = -self.truth
        self.bank[:, 3, 13] = self.truth
        self.bank[:, :, 149] = self.truth
        self.bank[:, :, 151] = -self.truth
        self.bank[:, :, 152] = self.truth
        self.bank[:, :, 394] = -self.truth
        groups, changes = self.result()
        for m in (0, 1):
            np.testing.assert_allclose(
                changes[m], [[0.5, 0.5, 0.25, 0], [0.5, 0.5, 0, 0.5]]
            )
        for i, value in enumerate([0.5, 0.75, 1, 0, 0.5, 1]):
            np.testing.assert_allclose(groups[..., i], value)
        np.testing.assert_allclose(groups[..., 6:-1], 0.5)
        np.testing.assert_array_equal(groups[..., -1], 0)
        np.testing.assert_allclose(
            (groups[..., 0] - groups[..., 1]).mean(0),
            (changes[..., 2] - changes[..., 3]).sum(-1),
        )

    def test_calibration_and_error_dependence(self):
        self.mass[0] = 0
        for j in range(5):
            self.mass[0, j, j] = 1
        # Only full persistence, initially clean, variant 1, both observations wrong.
        first = self.index[:, 0] == 0
        self.trigger[:, 4, 0, 1, 1, 1, first] = True
        self.bank[:, :, 150] = self.truth
        self.bank[:, :, 152:] = -self.truth
        groups, changes = self.result()
        prob = 0.7 * 0.5 * 0.2 / 5
        np.testing.assert_allclose(groups[0, :, 0], 0.5 + prob / 2)
        np.testing.assert_allclose(groups[0, :, 5:], 0.5 - prob / 2)
        np.testing.assert_allclose(groups[1:, :, 0], 0.5)
        np.testing.assert_allclose(changes[:, 0, 0], prob / 8)
        np.testing.assert_allclose(changes[:, 0, 2], prob / 16)
        np.testing.assert_array_equal(changes[:, 1], 0)
        self.bank[:, :, 150] = 0
        _, unchanged = self.result()
        np.testing.assert_allclose(unchanged[:, 0, 0], prob / 8)
        np.testing.assert_array_equal(unchanged[..., 1:], 0)

    def test_invalid_inputs(self):
        for field in (self.index, self.bank, self.state, self.mass, self.mode):
            saved = field.flat[0]
            field.flat[0] = 9
            with self.assertRaises(ValueError):
                self.result()
            field.flat[0] = saved
        self.trigger = self.trigger.astype(int)
        with self.assertRaises(ValueError):
            self.result()
