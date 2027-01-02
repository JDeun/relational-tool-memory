import unittest

import numpy as np
import rtm_carry_online_budget_stream_frontier as study


class TestFrontier(unittest.TestCase):
    def test_interior(self):
        obj = np.array([[0.0, 2.0, 1.0, 3.0]])
        restrictions = np.array([[0.3, -0.7, 0.3, -0.7], [0.6, 0.6, -0.4, -0.4]])
        r = study.certify(obj, restrictions)
        np.testing.assert_allclose(r["rates"], [0.3, 0.6])
        self.assertAlmostEqual(r["value"], 1.2)
        self.assertAlmostEqual(r["commonValue"], 0.9)

    def test_box(self):
        obj = np.array([[1.0, 2.0, 0.0, 1.0]])
        r = study.certify(obj, np.ones((1, 4)))
        self.assertAlmostEqual(r["upper"], 2.0)
        self.assertAlmostEqual(r["commonValue"], 1.0)
        with self.assertRaises(ValueError):
            study.certify(obj, -np.ones((1, 4)))
        with self.assertRaises(AssertionError):
            study.certify(obj, np.eye(4))
