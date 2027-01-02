"""Synthetic agreement and refitting checks for R7308."""

import unittest

import numpy as np
from rtm_repair_stablefit_check import project, refit
from test_repair_grounded_check import _oriented, _sample


class StableFitCheck(unittest.TestCase):
    def setUp(self):
        self.panels = [_sample(7308 + k) for k in range(5)]
        self.data, self.h = self.panels[0]

    def test_independent_augmented_refit_and_exclusion(self):
        actual = refit(self.panels)
        self.assertEqual(actual.shape, (5, 10))
        for held in range(5):
            x, y = [np.sqrt(8) * np.eye(10)], [np.zeros(10)]
            for i, (data, h) in enumerate(self.panels):
                if i == held:
                    continue
                z = _oriented(data, h, data["receipt"])
                x.append(z.reshape(-1, 10))
                side = data["index"][:, 2:3]
                y.append(np.repeat((1 - 2 * side) * [1, -1], 2))
            expected = np.linalg.lstsq(np.vstack(x), np.concatenate(y), rcond=None)[0]
            np.testing.assert_allclose(actual[held], expected, atol=1e-12, rtol=0)
        self.data["index"][:, 2] ^= 1
        self.h[:] = 1
        after = refit(self.panels)
        np.testing.assert_array_equal(actual[0], after[0])
        self.assertGreater(np.max(abs(actual[1:] - after[1:])), 1e-5)

    def test_clip_each_signed_case_before_averaging(self):
        w = np.random.default_rng(15).normal(size=(6, 10)) * 2
        self.data["index"] = self.data["index"][:, :2]
        mean, stable = project(self.data, self.h, w)
        self.assertEqual(mean.shape, (6, 4, 128, 2))
        self.assertEqual(stable.shape, (4, 128, 2))
        self.assertEqual(stable.dtype, bool)
        for i, direction in enumerate(((1, 1), (-1, -1), (-1, 1), (1, -1))):
            receipt = self.data["receipt"] * np.tile(direction, 32)
            z = _oriented(self.data, self.h, receipt)
            scores = np.stack([(z @ row).clip(-1, 1).mean(-1) for row in w])
            expected = (scores > 1e-12).all(0) | (scores < -1e-12).all(0)
            np.testing.assert_allclose(mean[:, i], scores, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(stable[i], expected)

    def test_strict_sign_and_display_locality(self):
        # Two identical variant contrasts on display zero, none on display one.
        h = np.ones_like(self.h)
        h[:, 0] = 0
        h[:, 0, :4, 0] = self.data["receipt"][self.data["order"]]
        h[:, 0, 4, 0] = 1
        w = np.ones((6, 10))
        for x, yes in (
            (1, True),
            (-1, False),
            (0, False),
            (1e-12, False),
            (1.1e-12, True),
        ):
            w[-1, 0] = x
            _, stable = project(self.data, h, w)
            self.assertTrue((stable[:2, :, 0] == yes).all())
            self.assertFalse(stable[2:].any())
            self.assertFalse(stable[:, :, 1].any())

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            refit(self.panels[:4])
        with self.assertRaises(ValueError):
            project(self.data, self.h, np.ones((5, 10)))
        with self.assertRaises(ValueError):
            project(self.data, self.h, np.full((6, 10), np.nan))
        self.data["index"][:, 2] = 2
        with self.assertRaises(ValueError):
            refit(self.panels)
