"""Synthetic R7636 scores and family-level inference."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoodd_score as s


def target():
    same = np.empty((32, 8, 4), np.int8)
    for j, (_, left, right) in enumerate(np.ndindex(2, 2, 2)):
        for w, (a, b) in enumerate(np.ndindex(2, 2)):
            same[:, j, w] = 1 if (a ^ left) == (b ^ right) else -1
    return same


def fixture():
    v = np.zeros((2, 32, 8, 4, 11), np.int8)
    v[..., 0] = target()
    return {"vote": v}


class OddScore(unittest.TestCase):
    def test_perfect_and_diagnostics(self):
        z = fixture()
        z["vote"][..., 9:] = target()[..., None]
        y = s.evaluate(z)
        for key, shape in (
            ("expected", (2, 11)),
            ("groups", (2, 8, 11)),
            ("language", (2, 2, 11)),
        ):
            self.assertEqual(y[key].shape, shape)
            np.testing.assert_array_equal(y[key][..., [0, 9, 10]], 1.0)
            np.testing.assert_array_equal(y[key][..., 1:9], 0.5)
        self.assertEqual(y["gain"].shape, (2, 8))
        np.testing.assert_array_equal(y["gain"], 0.5)
        np.testing.assert_array_equal(y["p"], 2 / 256)
        np.testing.assert_array_equal(y["adjusted"], 32 / 256)
        self.assertEqual(y["jointP"], 2 / 256)
        self.assertTrue(y["passed"].all())

    def test_language_and_family_controls(self):
        z = fixture()
        v = z["vote"]
        v[0, :, :4, :, 1] = target()[:, :4]
        v[1, :16, :, :, 2] = target()[:16]
        v[1, ..., 8] = target()
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["language"][0, :, 1], [1, 0.5])
        np.testing.assert_array_equal(y["groups"][1, :, 2], [1] * 4 + [0.5] * 4)
        self.assertEqual(y["p"][1, 1], 2 / 16)
        self.assertEqual(y["jointP"], 1)
        np.testing.assert_array_equal(
            np.argwhere(~y["passed"]), [[0, 0], [1, 1], [1, 7]]
        )

    def test_effect_threshold_only(self):
        # Eight families improve in both languages. The first model exceeds
        # two points at 53.125%, the other gains only 1.5625 points.
        z = fixture()
        v = z["vote"]
        v[..., 0] = 0
        for lang in (0, 4):
            v[:, ::4, lang, :2, 0] = target()[::4, lang, :2]
            v[0, ::4, lang, 2:, 0] = target()[::4, lang, 2:]
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["expected"][:, 0], [0.53125, 0.515625])
        np.testing.assert_array_equal(y["p"], 2 / 256)
        self.assertTrue(y["passed"][0].all())
        self.assertFalse(y["passed"][1].any())

    def test_shape_and_freeze(self):
        z = fixture()
        with self.assertRaises(ValueError):
            s.evaluate({"vote": z["vote"][..., :10]})
        with patch.object(s, "PINS", {7635: "changed"}), self.assertRaises(ValueError):
            s.report()
        with (
            patch.object(s, "PINS", {7635: s.LOCK}),
            patch.object(s.io, "load", return_value=z),
        ):
            meta, y = s.report()
        self.assertEqual(meta["run"], 7636)
        self.assertTrue(y["passed"].all())
