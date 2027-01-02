"""Threshold invariance under increasing transforms and held data isolation."""

import unittest

import numpy as np
import rtm_link_threshold as trial


class Tuning(unittest.TestCase):
    def test_resolution(self):
        rng = np.random.default_rng(1170)
        train = rng.integers(-4, 5, size=128).astype(float)
        train[0] = np.nextafter(2.0, np.inf)
        held = rng.normal(size=192)
        cost = trial.study.fit.Assignment(
            rng.integers(0, 12, 128), np.arange(128) ^ 32, "cpu"
        )
        z = np.r_[train, held]
        ref = z > 0
        cut, meta = trial.fit_threshold(cost, z, ref)
        self.assertEqual(meta["candidates"], len(np.unique(train)) + 1)
        z[128:] = np.nan
        self.assertEqual(trial.fit_threshold(cost, z, ref), (cut, meta))
        c2, m2 = trial.fit_threshold(cost, z * 2, ref)
        np.testing.assert_array_equal(train > cut, train * 2 > c2)
        self.assertEqual(meta, m2)
        self.assertEqual(trial.changes(z, z * 2)["reversed"], 0)
