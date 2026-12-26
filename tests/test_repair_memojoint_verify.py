"""Synthetic contrast, tie, intervention and style checks for R7514."""

import unittest

import numpy as np
import rtm_repair_memojoint_verify as verifier


def _raw():
    return [{"logits": np.zeros((13, 2, 1024, 2))} for _ in range(2)]


class JointVerify(unittest.TestCase):
    def test_world_display_and_control_subtraction(self):
        raw = _raw()
        x = raw[0]["logits"].reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)
        # model zero, world one, item three, Korean, both aliases one, slip one
        selected = x[:, 1, 3, 1, 1, 1, 1]
        selected[:] = [[2, -3], [6, 8]]
        selected[1, 0, 0] += 4
        selected[11, 0, 1] += 6
        selected[12, 1, 1] += 5
        x[1, 1, 3, 1, 0, 1, 1, 0, 0] = 99  # slip request, excluded
        z = verifier.decisions(raw)
        ix = (0, 3, 1, 1, 1, 1)
        np.testing.assert_array_equal(z["margin"][ix], [4, -1, -6, 5, 1.5, 2])
        np.testing.assert_array_equal(z["votes"][ix], [1, -1, -1, 1, 1, 1])
        y = verifier.recount(z)
        np.testing.assert_array_equal(y["different"], [1, 0])
        np.testing.assert_array_equal(y["opposed"], [1, 0])
        np.testing.assert_array_equal(y["small"], [0, 0])
        np.testing.assert_array_equal(y["distance"], [1 / 512, 0])
        self.assertEqual(y["accuracy"][0, 0], 511 / 1024)
        self.assertEqual(y["language"][0, 1, 1], 257 / 512)

    def test_ties_and_inclusive_small_threshold(self):
        raw = _raw()
        x = raw[0]["logits"]
        x[1, 0, :4:2, 0] = [1e-12, 1e-4]
        x[11, 0, :4:2, 0] = [-1, -1]
        z = verifier.decisions(raw)
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 0, :, 0, 0], [0, 1])
        y = verifier.recount(z)
        np.testing.assert_array_equal(y["different"], [2, 0])
        np.testing.assert_array_equal(y["small"], [2, 0])
        np.testing.assert_array_equal(y["distance"], [1.5 / 512, 0])
        np.testing.assert_array_equal(y["opposed"], 0)

    def test_language_gate_and_tampering(self):
        raw = _raw()
        for model, capture in enumerate(raw):
            x = capture["logits"].reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)
            for world in (0, 1):
                x[1, world, :, : 2 - model, :, :, :, 0, 0] = 1 - 2 * world
        z = verifier.decisions(raw)
        y = verifier.recount(z)
        result = verifier.verify(raw, z, y)
        np.testing.assert_array_equal(result["accuracy"][:, 0], [1, 0.75])
        np.testing.assert_array_equal(result["valid"], [True, False])
        np.testing.assert_array_equal(result["adjusted"], 6 * 2 / 65536)
        y["valid"][1] = True
        with self.assertRaises(AssertionError):
            verifier.verify(raw, z, y)
        y["valid"][1] = False
        z["margin"].flat[0] += 0.01
        with self.assertRaises(AssertionError):
            verifier.verify(raw, z, y)

    def test_shared_style_and_holm(self):
        points = np.ones((2, 32, 6), dtype=np.int64)
        points[0, :8, 1] = 2
        points[0, :9, 2] = 0
        points[0, :16, 3] = 2
        points[0, 16:, 3] = 0
        # The third contrast cancels within each style, including both signs.
        adjusted = verifier._adjusted(points)
        np.testing.assert_array_equal(adjusted[0], [5 * 2 / 256, 6 * 2 / 512, 1])
        np.testing.assert_array_equal(adjusted[1], 1)
