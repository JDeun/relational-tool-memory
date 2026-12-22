import unittest

import numpy as np
import rtm_repair_memobind_score as s
import rtm_repair_memobind_verify as v
from test_repair_memobind_policy import synthetic


class EvaluationTest(unittest.TestCase):
    def test_checks(self):
        z = s.p.policy(*synthetic())
        a = s.evaluate(z)
        b = v.rebuild(z)
        for k, t in b.items():
            np.testing.assert_array_equal(a[k][..., :7] if k == "accuracy" else a[k], t)
        np.testing.assert_array_equal(a["accuracy"], a["bySource"].mean(1))
        self.assertTrue((a["functionOnly"][:, 2] == a["bySource"][:, 1, 2]).all())

    def test_both_reversed(self):
        z = s.p.policy(*synthetic())
        z["function"][:] = z["requested"][:] = [-1.0, 1.0]
        z["gates"][..., 0] = np.eye(2, dtype=bool)
        a = s.evaluate(z)
        np.testing.assert_array_equal(a["component"][..., 3], np.ones((2, 2)))
        self.assertTrue(a["gatePass"][:, 0].all())
        z["gates"][0, 0, 0, 0, 0, 0] = False
        with self.assertRaises(ValueError):
            s.evaluate(z)

    def test_sign(self):
        self.assertEqual(s.exact(np.full(16, 128)), 2)
        self.assertEqual(s.exact(np.zeros(16, int)), 65536)
        with self.assertRaises(ValueError):
            s.exact(np.zeros(32, int))
