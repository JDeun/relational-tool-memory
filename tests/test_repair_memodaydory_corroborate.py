"""Check confidence boundaries and opportunity counting with fabricated rows."""

import unittest

import numpy as np
import rtm_repair_memodaydory_corroborate as g


class Corroborate(unittest.TestCase):
    def test_one_sided_selection(self):
        h = np.eye(8)
        now = np.array([0.25, 0.1, -0.9, 0.1, 0.2, 0.1, 0.1, -0.5])
        before = now.copy()
        before[2] = 0.01
        z = g.select(before, now, np.array([0.25, 0.7, 0.8, -2.0]), h)
        np.testing.assert_array_equal(z["gate"], [True, False, False, True])
        np.testing.assert_allclose(z["a"], [0, 0.0125, 0, 0, 0, 0, 0.05, 0])
        before[0] = 0
        self.assertFalse(g.select(before, now, np.ones(4), h)["gate"][0])

    def test_exact_direct_comparison(self):
        rng = np.random.default_rng(71820)
        z = g.write(
            rng.normal(size=(8, 12)), rng.normal(size=12), rng.normal(size=8) * 0.05
        )
        np.testing.assert_allclose(z["post"], z["scalar"], atol=1e-12)
        np.testing.assert_array_equal(z["pre"], z["erased"])
        np.testing.assert_array_equal(z["post"], z["reapplied"])

    def test_plan_integrity(self):
        rng = np.random.default_rng(81201)
        y = rng.random((8, 8)) > 0.5
        layout = rng.permutation(32).reshape(8, 4)
        z = g.plan(rng.normal(size=(8, 34, 8, 6)), rng.normal(size=(8, 8)), layout, y)
        ordered = y.ravel()[z["physical"]]
        report = g.audit(z, ordered)
        self.assertTrue(report["parity"])
        self.assertEqual(
            report["advance"],
            sum(i > 0 for i in report["eligibleErrorsByScenario"]) >= 2,
        )
        z["scalar"][0, 0] += 1
        self.assertFalse(g.audit(z, ordered)["parity"])
