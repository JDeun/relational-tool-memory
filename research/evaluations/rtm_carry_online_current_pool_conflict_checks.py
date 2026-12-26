"""R2680. Observable gate semantics and gain accounting."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_conflict as exp


class Conflict(unittest.TestCase):
    def test_directions(self):
        b = np.full(6, 0.5)
        local = np.array([0.6, 0.4, 0.6, 0.4, 0.5, 0.8])
        f = np.array([0.55, 0.7, 0.7, 0.1, 0.6, 0.8])
        np.testing.assert_array_equal(exp.conflict(b, local, f), [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(
            exp.conflict(b, local, f), exp.conflict(1 - b, 1 - local, 1 - f)
        )

    def test_strict_threshold(self):
        e = exp.EPS
        self.assertFalse(exp.conflict(0, e, 0))
        self.assertFalse(exp.conflict(0, e * 2, e))
        self.assertTrue(exp.conflict(0, e * 2, 0))

    def test_same_mask(self):
        raw = {
            k: np.array([v / 16, v / 16])
            for v, k in enumerate(("none", "internal", *exp.MAIN))
        }
        pred = exp.select(raw, np.array([True, False]))
        for k in ("internal", *exp.MAIN[:7]):
            np.testing.assert_array_equal(pred[k], [raw[k][0], raw["full"][1]])
        np.testing.assert_array_equal(pred["original"], raw["internal"])

    def test_weighted_partition(self):
        gate = np.zeros((1, 9, 5), bool)
        gate[0, 0, 0] = True
        gate[0, 1, 1] = True
        y = np.arange(5).reshape(1, 1, 5)
        masks = {
            k: y == i
            for i, k in enumerate(("change", "fault", "returnedRule", "returnedFault"))
        }
        parts = exp.partition(gate, y, masks)
        self.assertEqual(parts["change"]["frequency"], 0.5)
        self.assertEqual(parts["fault"]["frequency"], 0.0625)
        self.assertEqual(parts["remainder"]["contribution"], 0.8)
        self.assertEqual(parts["all"]["gain"], 2.0)


if __name__ == "__main__":
    unittest.main()
