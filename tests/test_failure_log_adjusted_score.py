"""Keep actual purchase and architecture gates independent of null harm reduction."""

import unittest

import numpy as np
import rtm_failure_log_adjusted_score as score


class Gates(unittest.TestCase):
    def test_purchase_required_and_baselines_named(self):
        self.assertEqual(score.SINGLE, 32)
        self.assertEqual(score.IGNORE, 35)
        cell = np.arange(8192) % 4
        x = np.full((2, 40, 8192), 0.08)
        x[:, 0] = 0.0807
        x[:, score.SINGLE] = 0.084
        rate = np.zeros((2, 40))
        rate[0, 0] = 1 / 8192
        stats = score.analyze(x, cell, rate)
        np.testing.assert_array_equal(stats["passed"], [True, False])
        np.testing.assert_array_equal(stats["architecture"], [False, False])
        x[:, 0] = 0.0811
        self.assertFalse(score.analyze(x, cell, rate)["passed"].any())

    def test_last_control_and_exact_ties(self):
        cell = np.arange(8192) % 4
        x = np.full((2, 40, 8192), 0.076)
        x[:, 0] = 0.074
        x[1, -1] = x[1, 0]
        stats = score.analyze(x, cell, np.ones((2, 40)))
        np.testing.assert_array_equal(stats["architecture"], [True, False])
        self.assertEqual(stats["gain"].shape, (2, 39))

    def test_default_seed_unchanged(self):
        mix = score.task.mix
        x, _ = mix.plan.blind.generate()
        old = mix.plan.io.load(mix.plan.blind.DEST, mix.plan.PUBLIC)
        for key, values in x.items():
            np.testing.assert_array_equal(values, old[key])
