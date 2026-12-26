"""Exhaustive binary activity cases and invariance to relabeling."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_detection as study


class DetectionChecks(unittest.TestCase):
    def test_endpoint_and_interior(self):
        u, v, p, q, a, y = np.array(
            list(product(*([[0.0, 0.2, 1.0]] * 4 + [[0.0, 1.0]] * 2)))
        ).T
        result = study.decompose(u, v, p, q, a, y)
        swapped = study.decompose(v, u, 1 - p, 1 - q, 1 - a, y)
        for k, z in result.items():
            np.testing.assert_allclose(z, swapped[k], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result["residual"][(u == v) | (p == q)], 0)
        self.assertTrue(((result["detection"] > 0) & (result["tool"] < 0)).any())
