"""Construction, order, timing choices and rejection of altered witnesses."""

import unittest

import numpy as np
import rtm_repair_memodaydory_cone as cg


class ConstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.epoch = cg.load_inputs()
        cls.data = cg.freeze(cls.epoch)

    def test_all_geometry(self):
        audit = cg.audit(self.data, self.epoch)
        self.assertTrue(audit["earlyExact"])
        self.assertTrue(audit["lateExact"])

    def test_decision_and_timing(self):
        x = self.data
        late, early, either = x["positions"]
        self.assertTrue(np.isin(late, [0, 1]).all())
        self.assertTrue(np.isin(early, [0, 2]).all())
        np.testing.assert_array_equal(either[x["reachable"]], 1)
        np.testing.assert_array_equal(either[~x["reachable"] & x["early"]], 2)
        np.testing.assert_array_equal(x["stages"][:2], x["stages"][2:])

    def test_swapped_goal(self):
        x = self.data
        pred = x["pred"].copy()
        pred[0, 14, 1] *= -1
        with self.assertRaises(AssertionError):
            cg.audit({**x, "pred": pred}, self.epoch)

    def test_project_oblique_line(self):
        normals = np.array([[[0.5, 0.0], [0.5, 0.5]]] * 3)
        rhs = np.array([[0.0, -1.0], [0.5, -1.0], [0.5, 0.75]])
        np.testing.assert_allclose(
            cg.project_pair(normals, rhs), [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5]]
        )
