import unittest

import numpy as np
import rtm_carry_online_budget_stream_envelope as study


class TestEnvelope(unittest.TestCase):
    def test_independent_active_faces(self):
        obj = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
        g = np.array([[-0.4, 1.0, 0.0, 0.0, 0.0], [-0.7, 0.0, 1.0, 0.0, 0.0]])
        r = study.certify(obj, g)
        np.testing.assert_allclose(r["x"], [0.4, 0.7], atol=1e-11)
        self.assertAlmostEqual(r["upper"], -0.65)
        same = study.certify(study.diagonal(obj), study.diagonal(g))
        self.assertAlmostEqual(same["lower"], -0.98)

    def test_curved_and_box(self):
        obj = np.array([0.0, 0.0, 3.0, 1.0, 1.0])
        g = np.array([[-0.75, 2.0, 0.0, 1.0, 0.0]])
        r = study.certify(obj, g)
        np.testing.assert_allclose(r["x"], [0.5, 1.0])
        self.assertAlmostEqual(r["upper"], 1.75)
        self.assertAlmostEqual(r["lower"], r["upper"])
        with self.assertRaises(ValueError):
            study.peak(np.array([1.0, 0.0, -1.0]))

    def test_no_constraint_cost(self):
        x, upper = study.peak(np.array([0.5, 1.0, 0.0, 1.0, 0.0]))
        self.assertAlmostEqual(upper, 0.75)
        self.assertAlmostEqual(x[0], 0.5)
