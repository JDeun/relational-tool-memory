"""Synthetic checks for continuous mixtures and forced stopping."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_simplex as method


class Simplex(unittest.TestCase):
    @staticmethod
    def contradictory(margin):
        # Two histories need opposite vertices. The first slot must fire on both.
        v = np.zeros((2, 1, 3, 2))
        v[:, 0, 0, :] = np.eye(2)
        z = np.full((2, 1, 3), -2 * np.tanh(margin))
        r = np.full((2, 1, 4), -2.0)
        r[..., 0] = 1.0
        return method.compress(v, z, r, np.zeros((2, 1), int), np.ones(1))

    def test_excluded(self):
        tree = self.contradictory(0.7)
        self.assertEqual(method.search(tree, 2, 1)["status"], "unresolved")
        s = method.search(tree, 2)
        self.assertEqual(s["status"], "excluded")
        self.assertEqual((s["upper"], s["root"], s["nodes"]), (-1.0, 2.0, 3))

    def test_interior(self):
        s = method.search(self.contradictory(0.4), 2)
        self.assertEqual(s["status"], "feasible")
        self.assertEqual(s["witness"]["coeff"], [0.5, 0.5])

    def test_shared_prefix(self):
        v = np.ones((1, 2, 3, 2))
        v[..., 1] = -1
        z = np.zeros((1, 2, 3))
        g = np.array([[[1.0, -1, -1, -1], [-1.0, 1, 1, 1]]])
        for bit, expected in [(2, 0.0), (1, 1.0)]:
            tree = method.compress(v, z, g, np.array([[0, bit]]), np.full(2, 0.5))
            self.assertEqual(method.envelope(tree, np.eye(2))[0], expected)
