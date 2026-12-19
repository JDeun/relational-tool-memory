import unittest

import numpy as np
import rtm_carry_online_budget_strength_transfer as trial


class TestTransfer(unittest.TestCase):
    def test_only_relation(self):
        x = np.ones((3, 2, 8))
        x[:, 0, 4:7] = [[0, 0, 0], [0.25, 0.75, 0], [0, 1, 0]]
        original = x.copy()
        w = np.random.default_rng(3).normal(size=(5, 2, 8, 8))
        changed, s, err = trial.transform(x, w)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(changed[:, 0], x[:, 0])
        np.testing.assert_array_equal(s, [0, 0.5, 1])
        np.testing.assert_array_equal(changed[:, 1], x[:, 1] * s[:, None])
        self.assertLess(err, 1e-12)

    def test_check_all_channels_and_controls(self):
        old = np.random.default_rng(4).normal(size=(5, 3, 3, 4))
        old[:, 1] = 0
        probe = [2, 0]
        s = np.array([0.2, 0.3, 0.8])
        y = np.concatenate([old * s[None, None, :, None], old[:, :, probe]], axis=2)
        self.assertEqual(trial.compare(y, old, s, probe), [0, 0])
        for index in [(0, 1, 0, 0), (3, 2, 0, 3), (1, 0, 4, 2)]:
            bad = y.copy()
            bad[index] += 1e-7
            with self.assertRaises(AssertionError):
                trial.compare(bad, old, s, probe)
