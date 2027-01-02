"""Exact arithmetic examples for the nonlinear attribution."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_orbit_motion as test


@unittest.skipIf(torch is None, "requires torch")
class ResponseTests(unittest.TestCase):
    def test_pure_linear_and_reversal(self):
        a = np.ones((8, 8, 2), np.float32)
        w = np.array([1.0, 0.0])
        d = np.zeros_like(a)
        d[0, :3, 0] = -2
        out = a + d
        truth = np.ones((8, 8), bool)
        first, _ = test.decompose(a, d, out, w, truth)
        self.assertEqual(first["zero"], 3)
        out[0, 0, 0] = out[0, 1, 0] = 1
        truth[0, 0] = False
        second, _ = test.decompose(a, d, out, w, truth)
        self.assertEqual(second["gains"], 1)
        self.assertEqual(second["losses"], 1)
        self.assertEqual(second["ratioMax"], 2.0)

    def test_constant_probability(self):
        y = np.ones((8, 8), bool)
        y[0, 0] = False
        s = test.strength(np.ones((8, 8)) * 0.5, y, y)
        self.assertEqual(
            s,
            {
                "learned": 0.25,
                "half": 0.25,
                "zero": 1 / 32,
                "one": 31 / 32,
                "history": 0.0,
            },
        )
