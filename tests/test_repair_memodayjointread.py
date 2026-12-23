"""CPU regression checks for the paired residual readers."""

import unittest

import numpy as np
from rtm_repair_memodayjointread_audit import audit
from rtm_repair_memodayjointread_data import ARMS, read
from rtm_repair_memodayjointread_fit import pairs
from rtm_repair_memodayjointread_policy import grid
from rtm_repair_memodaymixfit_fit import blend, fit, states


def synthetic(rng, rows):
    def draw(*prefix):
        return rng.normal(size=(*prefix, rows, 4, 7)).astype(np.float32)

    x, z, mixed = draw(2), draw(2), draw(2, 9)
    mixed[:, 0], mixed[:, 8] = z[1], z[0]
    return {"x": x, "z": z, "combined": mixed, "off": draw()}


class JointRead(unittest.TestCase):
    def test_paired_features(self):
        raw = synthetic(np.random.default_rng(9436), 8)
        mixed = raw["combined"]
        features = list(pairs(raw, mixed))
        self.assertEqual(len(features), 5)
        for a in features:
            self.assertEqual(a.shape, (9, 8, 4, 14))
            self.assertEqual(a.dtype, np.float64)
        left, right = raw["x"].astype(np.float64)
        before, after = raw["z"].astype(np.float64)
        for j in range(9):
            p = j / 8
            x = p * left + (1 - p) * right
            z = p * before + (1 - p) * after
            terms = (
                mixed[0, j] - x,
                z - x,
                mixed[1, j] - x,
                x,
                p * (1 - p) * abs(left - right),
            )
            for a, term in zip(features, terms, strict=True):
                np.testing.assert_array_equal(a[j, ..., :7], x)
                np.testing.assert_array_equal(a[j, ..., 7:], term)
        for j, side in ((0, 1), (8, 0)):
            pure = raw["z"][side].astype(np.float64) - raw["x"][side]
            for a in features[:3]:
                np.testing.assert_array_equal(a[j, ..., 7:], pure)
            np.testing.assert_array_equal(features[4][j, ..., 7:], 0)

    def test_duplicate_and_independent_scores(self):
        rng = np.random.default_rng(9439)
        train = synthetic(rng, 8)
        target = blend(rng.choice([-1.0, 1.0], size=(2, 8, 4)))
        fitted, legacy = {}, {}
        mixed = train["combined"]
        for name, a in zip(ARMS[:5], pairs(train, mixed), strict=True):
            fitted.update(fit(name, a, target))
        for name, a in states(train, mixed):
            legacy.update(fit(name, a, target))
        raw = synthetic(rng, 64)
        scores = grid(raw, fitted, legacy)
        np.testing.assert_allclose(scores[3], scores[8], atol=1e-10, rtol=0)
        self.assertLessEqual(audit(raw, fitted, legacy, scores), 1e-9)
        scores[5, 3, 1, 4] += 0.01
        with self.assertRaises(AssertionError):
            audit(raw, fitted, legacy, scores)

    def test_saved(self):
        self.assertTrue(read(9441)["reproduced"])
        saved = read(9440)
        self.assertTrue(saved["restored"])
        np.testing.assert_array_equal(saved["hits"][..., :2], saved["hits"][..., 2:])
