"""Exhaust both tool states and actions and check randomized mixtures."""

import unittest

import numpy as np
from rtm_repair_memodayroute_switch import potential


class SwitchTest(unittest.TestCase):
    def test_four_cells(self):
        old, action = np.indices((2, 2))
        actual = potential(old, action)
        np.testing.assert_allclose(actual[..., 0], [[0.98, 0.02], [0.02, 0.98]])
        np.testing.assert_allclose(actual[..., 1], [[0.02, 0.98], [0.98, 0.02]])
        np.testing.assert_allclose(actual[..., 2], 0.04 + 0.92 * actual[..., 0])
        for p in np.linspace(0, 1, 21):
            blended = actual[:, 0] * p + actual[:, 1] * (1 - p)
            np.testing.assert_allclose(blended[:, :2].sum(1), 1)

    def test_uninformative_switch(self):
        for state in range(2):
            for action in range(2):
                self.assertAlmostEqual(potential(state, action, hazard=0.5)[2], 0.5)
        with self.assertRaises(ValueError):
            potential(2, 0)
        with self.assertRaises(ValueError):
            potential([0, 1], [1])
