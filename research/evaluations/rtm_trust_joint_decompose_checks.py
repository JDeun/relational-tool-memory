"""Synthetic checks for the symmetric two-factor loss decomposition."""

import unittest

import numpy as np
import rtm_trust_joint_decompose as s


class Contrasts(unittest.TestCase):
    def test_single_effect(self):
        x = np.linspace(0, 1, 120)
        y = x**2
        for data, k, l in (
            ((x, y, x, y), "location", "confirmation"),
            ((x, x, y, y), "confirmation", "location"),
        ):
            z = s.contrasts(*data)
            np.testing.assert_allclose(z[k], x - y)
            np.testing.assert_allclose(z[l], 0.0)
            np.testing.assert_allclose(z["interaction"], 0.0)

    def test_interaction_only(self):
        a = np.ones(64)
        data = s.contrasts(a, a, a, a * 0.25)
        np.testing.assert_allclose(data["interaction"], 0.75)
        for k in ("location", "confirmation"):
            np.testing.assert_allclose(data[k], 0.375)
