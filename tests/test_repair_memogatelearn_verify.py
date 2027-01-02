"""Synthetic independent checks of archived-gate scoring and action frequency."""

import unittest

import numpy as np
import rtm_repair_memogatelearn_verify as check


class GateVerification(unittest.TestCase):
    def setUp(self):
        old, new = np.indices((2, 2))
        i, j = np.indices((13, 13)).reshape(2, -1)
        v = np.zeros((2, 3, 64, 2, 2, 2, 17), dtype=np.int8)
        v[..., 0] = 1 - 2 * old
        v[..., 14] = 1 - 2 * new
        v[..., 15] = 2 * old - 1
        v[..., 8] = 1 - 2 * new
        v[..., 11] = 2 * new - 1
        v[..., 12] = 1 - 2 * old
        self.x = {
            "vote": v,
            "profile": np.where(abs(i - j) < 2, 1, 2 * (j > i)),
            "rates": np.array(check._RATES) / 20,
        }
        self.a = {"actions": np.zeros((3, 169, 64, 2, 2, 2, 3), dtype=np.int8)}

    def test_standalone_readers(self):
        self.a["actions"][0] = [1, 2, 0]
        self.a["actions"][2] = [2, 1, 0]
        y = check._rebuild(self.x, self.a)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 2, 19))
        self.assertEqual(y["summary"].shape, (2, 2, 19))
        self.assertEqual(y["frequency"].shape, (3, 5, 2, 3, 3))
        for r, (e, f) in enumerate(self.x["rates"]):
            for condition in range(2):
                # Uniform correction halves the probability of error at either location.
                h, b = e / (1 + condition), f / (1 + condition)
                row = y["groups"][0, 0, r, condition]
                np.testing.assert_allclose(
                    row[[0, 1, 2, 3, 5, 6]], [1 - b, 1 - h, 1 - b, h, h, 1 - h]
                )
                np.testing.assert_allclose(row[7:12], 0.5)
                np.testing.assert_allclose(
                    row[12:18], [1 - b, 1 - h, b, 1 - b, b, 1 - h]
                )
                np.testing.assert_allclose(y["groups"][1, :, r, condition, 0], 1 - h)
                np.testing.assert_allclose(
                    y["frequency"][2, r, condition], np.eye(3)[[2, 1, 0]], atol=1e-12
                )

    def test_post_check_choice(self):
        # Trigger the old-slot suppression only on disagreeing records.
        # This chooses the recent observation for every possible pair.
        self.a["actions"][..., 0] = np.eye(2, dtype=int) * -1 + 1
        y = check._rebuild(self.x, self.a)
        np.testing.assert_allclose(y["groups"][..., 0], y["groups"][..., 2])
        for r, (e, f) in enumerate(self.x["rates"]):
            disagreement = (e * (1 - f) + f * (1 - e), (e + f) / 2)
            np.testing.assert_allclose(y["frequency"][0, r, :, 0, 1], disagreement)
        y["frequency"][0, 0, 0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            check.verify(self.x, self.a, y)

    def test_thresholds(self):
        v = self.x["vote"]
        choices = check._readouts(v, self.a["actions"], self.x["profile"])
        for i, j, action in ((2, 0, 1), (1, 0, 0), (0, 1, 0), (0, 2, 2)):
            out = choices[:, 13 * i + j]
            np.testing.assert_array_equal(out[..., 4], out[..., 1 + action])
            np.testing.assert_array_equal(out[..., 18], out[..., (12, 16, 17)[action]])

    def test_invalid_rule(self):
        self.a["actions"][2, 1, 1, 1, 1, 1, 0] = 3
        with self.assertRaises(ValueError):
            check._rebuild(self.x, self.a)
