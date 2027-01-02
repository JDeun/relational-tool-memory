"""Selective release versus fixed and direct-rule actions on synthetic requests."""

import unittest

import numpy as np
from rtm_repair_memotwinignore_metrics import check, metrics


def panel():
    group = np.random.default_rng(301).permutation(128) // 8
    success = np.zeros((128, 2, 4), bool)
    success[:, :, 0] = True
    success[:, 0, 1] = True
    success[:, 1, 2] = True
    return success, group


class TestTwinIgnore(unittest.TestCase):
    def test_scenario_means_and_internal_control(self):
        success, group = panel()
        z = metrics(success, group)
        check(success, group, z)
        np.testing.assert_array_equal(z["counts"], [[128, 128, 0, 0], [128, 0, 128, 0]])
        np.testing.assert_array_equal(z["delta"], [0.5, 0.5, 1])
        np.testing.assert_array_equal(z["interval"], [[0.5, 0.5], [0.5, 0.5], [1, 1]])
        self.assertEqual(z["loss"], 0)
        self.assertTrue(z["improved"])
        self.assertTrue(z["internal"])
        success[:, :, 3] = True
        result = check(success, group, metrics(success, group))
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])

    def test_loss_uses_only_valid_history_and_is_signed(self):
        success, group = panel()
        for n in (2, 3):
            success[:n, 0, 0] = False
            result = check(success, group, metrics(success, group))
            self.assertEqual(result["loss"], n / 128)
            self.assertEqual(result["delta"][0], 0.5 - n / 256)
            self.assertEqual(result["improved"], n == 2)
            self.assertEqual(result["internal"], n == 2)
        success[:4, 0, 1] = False
        self.assertEqual(metrics(success, group)["loss"], -1 / 128)

    def test_paired_translations_and_strict_lower_bound(self):
        success, group = panel()
        success[:, :, 1] = True
        success[group % 8 == 0, :, 1] = False
        result = check(success, group, metrics(success, group))
        self.assertEqual(result["delta"][0], 0.125)
        self.assertEqual(result["interval"][0, 0], 0)
        self.assertFalse(result["improved"])
        self.assertFalse(result["internal"])
        # Every language pair contains the same total wins for this control.
        success[:, :, 1] = (group < 8)[:, None]
        result = check(success, group, metrics(success, group))
        np.testing.assert_array_equal(result["interval"][0], [0.5, 0.5])

    def test_detect_tampered_metrics(self):
        rng = np.random.default_rng(313)
        group = rng.permutation(128) % 16
        success = rng.random((128, 2, 4)) < 0.73
        z = metrics(success, group)
        self.assertEqual(set(check(success, group, z)), set(z))
        for name, value in z.items():
            bad = np.array(value)
            if bad.dtype.kind == "b":
                bad = ~bad
            else:
                bad.flat[0] += 0.125 if bad.dtype.kind == "f" else 1
            with self.subTest(name=name), self.assertRaises(AssertionError):
                check(success, group, dict(z, **{name: bad}))

    def test_invalid_panels(self):
        success, group = panel()
        for a, g in (
            (success[:, :, :3], group),
            (success.astype(int), group),
            (success, group[:127]),
            (success, group.astype(float)),
            (success, group % 8),
        ):
            with self.assertRaises(ValueError):
                metrics(a, g)
            with self.assertRaises(ValueError):
                check(a, g, {})
