"""Check pair symmetry, independence and scalar equivalence on unrelated arrays."""

import json
import unittest

import numpy as np
import rtm_repair_memodaydory_field_audit as audit
import rtm_repair_memodaydory_field_run as run


class FieldTests(unittest.TestCase):
    def test_global_sign_and_pair_marginals(self):
        rng = np.random.default_rng(717111)
        level = rng.normal(size=8) * 0.1
        trend = rng.normal(size=8)
        rel = rng.normal(size=4)
        scale = np.ones(3)
        length = np.full(8, 5.0)
        base = run.interact(level, trend, rel, scale, length)
        inv = run.interact(-level, -trend, rel, scale, length)
        reverse = run.interact(level, trend, -rel, scale, length)
        np.testing.assert_allclose(base["amplitude"], -inv["amplitude"])
        np.testing.assert_allclose(base["amplitude"], -reverse["amplitude"])
        direct = audit.enumerate_fields(base["unary"][None], base["coupling"][None])
        np.testing.assert_allclose(direct[0], base["joint"], rtol=0, atol=1e-14)

    def test_no_polarity_from_relation_alone(self):
        z = np.zeros(8)
        r = np.ones(4)
        x = run.interact(z, z, r, np.ones(3), np.ones(8))
        self.assertFalse(x["amplitude"].any())
        z[0] = 0.25
        x = run.interact(z, np.ones(8), r, np.ones(3), np.ones(8))
        self.assertEqual(x["amplitude"][0], 0.0)
        self.assertGreater(x["amplitude"][1], 0.0)
        self.assertFalse(
            run.interact(z, z, r, np.zeros(3), np.ones(8))["amplitude"].any()
        )

    def test_plan_and_omission(self):
        rng = np.random.default_rng(29949)
        states = rng.normal(size=(9, 34, 8, 13)).astype(np.float32)
        margin = rng.normal(size=(9, 8))
        truth = rng.random((8, 8)) > 0.5
        layout = rng.permutation(32).reshape(8, 4)
        rows = run.row_order(layout)
        for plan in run.PLANS:
            z = run.plan(states, margin, layout, truth, plan)
            y = truth.ravel()[rows]
            report = audit.metrics(z, y, rows)
            json.dumps(report, allow_nan=False)
            self.assertTrue(all(report["consistency"].values()))
            flipped = truth.copy()
            flipped.ravel()[rows[3, ::2]] ^= True
            other = run.plan(states, margin, layout, flipped, plan)
            for k in z:
                np.testing.assert_array_equal(z[k][3], other[k][3])
            z["score"][4, 5] += 1
            self.assertFalse(audit.metrics(z, y, rows)["advance"])
