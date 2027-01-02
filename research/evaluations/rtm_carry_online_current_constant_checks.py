"""Ties in the scalar fit and history rotation within observation-time strata."""

import unittest

import numpy as np
import rtm_carry_online_current_constant as c


class ConstantTests(unittest.TestCase):
    def test_tie(self):
        loss = np.zeros(len(c.GRID))
        self.assertEqual(c.GRID[c.choose(loss)], 0.0)
        loss[[90, 110]] = -1.0
        self.assertEqual(c.GRID[c.choose(loss)], -0.1)

    def test_rotate(self):
        z = np.broadcast_to(np.arange(256)[:, None, None], (256, 9, 64))
        on = np.ones((256, 1, 64), bool)
        on[127, :, :2] = False
        p = c.rotate(z, on)
        self.assertEqual(p[0, 0, 0], 126)
        self.assertEqual(p[0, 0, 2], 127)
        self.assertEqual(p[127, 8, 1], 0)
        self.assertEqual(p[128, 2, 0], 255)
