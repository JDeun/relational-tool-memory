"""Synthetic second-query priorities and panel rotations for R8389."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaycost_policy as policy


class DayCostTest(unittest.TestCase):
    def test_explicit_conditional_gain(self):
        rng = np.random.default_rng(97)
        p = rng.dirichlet(np.ones(4), size=(2, 8, 21, 4, 10)).astype("f4")
        mass = rng.random((8, 4, 4))
        mass[1, 3] = 0
        mass /= mass.sum((1, 2), keepdims=True)
        z = policy.freeze(p, mass)
        self.assertEqual(z["value"].shape, (2, 8, 4, 4))
        self.assertEqual(z["uncertainty"].shape, z["value"].shape)
        self.assertEqual(z["value"].dtype, np.float64)
        self.assertEqual(z["uncertainty"].dtype, np.float64)
        for model, i, r, k in np.ndindex(2, 8, 4, 4):
            tree = p[model, i, :, :, (0, 1, 2, 9)[k]].astype(float)
            value = uncertainty = 0.0
            for sku in range(4):
                first = tree[1 + r, sku]
                action = first.argmax()
                uncertainty += (1 - first[action]) / 4
                for s in range(4):
                    second = tree[5 + 4 * r + s, sku]
                    value += mass[i, r, s] * (max(second) - second[action]) / 4
            if mass[i, r].sum() > 0:
                value /= mass[i, r].sum()
            self.assertAlmostEqual(value, z["value"][model, i, r, k])
            self.assertAlmostEqual(uncertainty, z["uncertainty"][model, i, r, k])

    def test_confidence_shift_and_changed_action(self):
        p = np.full((2, 4, 21, 4, 10, 4), 0.25)
        p[:, :, 5:] = [1, 0, 0, 0]
        mass = np.zeros((4, 4, 4))
        mass[:, 2, 0] = 0.25
        mass[:, 2, 3] = 0.75
        # First forecast ties go to zero. More certainty about that same
        # action creates no gain. The last possible reply changes one SKU.
        p[1, :, 16, 3, 9] = [0, 0, 1, 0]
        z = policy.freeze(p, mass)
        np.testing.assert_array_equal(z["uncertainty"], 0.75)
        expected = np.zeros((2, 4, 4, 4))
        expected[1, :, 2, 3] = 0.75 / 4
        np.testing.assert_array_equal(z["value"], expected)

    def test_report_and_paired_rotation(self):
        tree = {
            "p": np.broadcast_to(np.float32(0.25), (2, 1024, 21, 4, 10, 4)),
            "mass": np.full((1024, 4, 4), 1 / 16),
        }
        with (
            patch.object(policy.base, "read", return_value=tree) as read,
            patch.object(policy, "PINS", {8386: "example"}),
        ):
            meta, z = policy.report()
        read.assert_called_once_with(8386)
        self.assertEqual(meta["sources"], ["example"])
        self.assertEqual(set(z), {"value", "uncertainty", "fork"})
        offset = np.random.default_rng(838901).permutation(np.arange(1024) % 4)
        for panel, assignments in enumerate(z["fork"]):
            np.testing.assert_array_equal(assignments, (offset + panel) % 4)
            np.testing.assert_array_equal(np.bincount(assignments), 256)
        np.testing.assert_array_equal(np.diff(np.sort(z["fork"], axis=0), axis=0), 1)

    def test_invalid_trees(self):
        p = np.full((2, 4, 21, 4, 10, 4), 0.25)
        mass = np.full((4, 4, 4), 1 / 16)
        with self.assertRaises(ValueError):
            policy.freeze(p[:, :3], mass[:3])
        with self.assertRaises(AssertionError):
            policy.freeze(p, mass * 2)
        p[0, 0, 0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            policy.freeze(p, mass)


if __name__ == "__main__":
    unittest.main()
