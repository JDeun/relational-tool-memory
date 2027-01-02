"""Regression checks for training with uncertain paired reports."""

import unittest

import numpy as np
import rtm_repair_memodaymixfit_data as m
from rtm_repair_memodaymixfit_audit import check
from rtm_repair_memodaymixfit_fit import blend, fit


class MixedTraining(unittest.TestCase):
    def test_fractional_and_symmetry(self):
        rng = np.random.default_rng(9386)
        x = rng.normal(size=(2, 64, 4, 8))
        y = rng.choice([-1.0, 1.0], size=(2, 64, 4))
        np.testing.assert_array_equal(blend(x[::-1]), blend(x)[::-1])
        np.testing.assert_array_equal(blend(y)[4], y.mean(0))
        h = fit("a", blend(x), blend(y))
        for lang in (0, 1):
            z = (blend(x)[:, lang::2].reshape(-1, 8) - h["a_loc"][lang]) / h["a_sd"][
                lang
            ]
            target = blend(y)[:, lang::2].ravel() - h["a_bias"][lang]
            primal = np.linalg.solve(z.T @ z / 9 + 0.8 * np.eye(8), z.T @ target / 9)
            np.testing.assert_allclose(h["a_w"][lang], primal, atol=1e-10)

    def test_saved(self):
        saved = m.read(9393)
        self.assertTrue(m.read(9394)["certified"].all())
        np.testing.assert_array_equal(saved["hits"][..., 1], saved["hits"][..., 4])
        self.assertTrue((np.diff(saved["ceiling"], axis=-1) >= 0).all())
        saved["split"][0, 1, 0, 1, 1] += 1
        with self.assertRaises(AssertionError):
            check(
                m.read(9386),
                m.evidence(),
                m.log.read(9361)["truth"],
                m.read(9392),
                saved,
            )
