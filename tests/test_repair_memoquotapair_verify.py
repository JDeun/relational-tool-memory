"""Synthetic paired gains and fixed controls for the R8055 replay."""

import unittest

import numpy as np
from rtm_repair_memoquotaact_score import score
from rtm_repair_memoquotapair_score import evaluate
from rtm_repair_memoquotapair_verify import verify
from rtm_repair_memoquotause_policy import design
from test_repair_memoquotaact_verify import fixture


def paired():
    d, y, _ = fixture()
    pred = y["pred"]
    pred[:, :, 0] = y["direct"][:, 0]
    pred[:, :, 8] = pred[:, :, 0]
    pred[:, :, 7] = pred[:, np.arange(64) ^ 4, 0]
    old_d = {k: v.copy() for k, v in d.items()}
    old_y = {k: v.copy() for k, v in y.items()}
    # Net gains are 7 + 7 - 1 units for one model and 4 + 4 + 4 for the other.
    previous = old_y["pred"]
    previous[0, [2, 7], 0] = (0, 1)
    previous[0, 3, 0] = (0, 7)
    previous[1, [0, 1, 4], 0] = (0, 1)
    previous[:, :, 8] = previous[:, :, 0]
    old_z = score(old_d, old_y)
    z = evaluate(d, y, design(d), old_z)
    return old_d, old_y, old_z, d, y, z


class TestPairedReplay(unittest.TestCase):
    def test_paired_threshold(self):
        result = verify(*paired())
        np.testing.assert_array_equal(result["gain"], np.array([13, 12]) / 256)
        np.testing.assert_array_equal(result["improve"], [True, False])
        self.assertTrue(result["pass"].all())
        self.assertTrue(result["use_pass"].all())

    def test_gain_requires_both_conditions(self):
        for arm, key in ((7, "use_pass"), (8, "pass")):
            old_d, old_y, old_z, d, y, _ = paired()
            y["pred"][0, 0, arm] = (0, 1)
            z = evaluate(d, y, design(d), old_z)
            with self.subTest(arm=arm):
                result = verify(old_d, old_y, old_z, d, y, z)
                self.assertFalse(result[key][0])
                self.assertGreater(result["gain"][0], 0.05)
                self.assertFalse(result["improve"][0])

    def test_input_and_baseline_changes(self):
        for field in ("weight", "direct", "off", "text"):
            args = paired()
            d, y = args[3:5]
            if field == "weight":
                d[field][0] = 0
            elif field == "direct":
                y[field][0, 1, 1] = 2
            else:
                y["pred"][0, 1, 1 if field == "off" else 2, 1] = 2
            with self.subTest(field=field), self.assertRaises(AssertionError):
                verify(*args)

    def test_metric_tampering(self):
        for name in ("gain", "improve", "use_changes", "byMode", "vsTable"):
            args = paired()
            values = args[-1][name]
            values.flat[0] = 1 if values.flat[0] == 0 else 0
            with self.subTest(name=name), self.assertRaises(AssertionError):
                verify(*args)


if __name__ == "__main__":
    unittest.main()
