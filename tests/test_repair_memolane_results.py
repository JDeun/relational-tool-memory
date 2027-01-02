"""Archived generation controls, cross-checks and adoption decisions for R8023–28."""

import unittest

import numpy as np
from rtm_prefix_locks import PINS
from test_repair_memofield_results import get


@unittest.skipUnless(all(i in PINS for i in range(8023, 8029)), "Awaiting R8028")
class LaneResults(unittest.TestCase):
    def test_controls(self):
        frozen = get(8026)
        cases = get(8023)
        for model, run in enumerate((8024, 8025)):
            r = get(run)
            for key in frozen:
                np.testing.assert_array_equal(frozen[key][model], r[key])
            for i, j in np.ndindex(32, 2):
                t = r["tokens"][i, j]
                k = int(r["position"][i, j])
                self.assertEqual(t[0, k], r["symbols"][2])
                self.assertEqual(t[1, k], r["symbols"][int(cases["fresh"][i])])
                self.assertEqual(np.count_nonzero(t[0] != t[1]), 1)
            np.testing.assert_array_equal(
                r["tokens"][::2, :, 0], r["tokens"][1::2, :, 0]
            )
            np.testing.assert_array_equal(
                r["generated"][::2, :, 0], r["generated"][1::2, :, 0]
            )
            self.assertLessEqual(r["restore"].max(), 0.003)
            self.assertLessEqual(r["contrast"][:, :, 0].max(), 0.003)
            self.assertTrue((r["movement"] > 0).all())

    def test_gates(self):
        y, z, u = map(get, (8026, 8027, 8028))
        for k in u:
            np.testing.assert_array_equal(z[k], u[k])
        self.assertTrue(z["direct"].all())
        self.assertTrue((z["checks"][..., 2] <= z["checks"][..., 1]).all())
        self.assertTrue((z["checks"][..., 1] <= z["checks"][..., 0]).all())
        np.testing.assert_array_equal(z["summary"], (z["changed"] + z["stable"]) / 2)
        for model in range(2):
            signal = sum(float(v) > 0.001 for v in y["contrast"][model, :, 1, 2])
            exact = z["checks"][model, ..., 2]
            paired = sum(
                bool(exact[i, 1, 2] and exact[i + 1, 1, 2]) for i in range(0, 32, 2)
            )
            self.assertEqual(signal, z["paths"][model])
            self.assertEqual(paired, z["paired"][model, 2])
            ok = paired >= 8 and signal >= 12
            for task in (0, 1):
                blank, text, slot = map(int, exact[:, task].sum(0))
                ok = ok and slot >= blank + 4 and slot >= text - 1
            self.assertEqual(bool(z["pass"][model]), ok)
