import unittest

import numpy as np
import rtm_carry_online_budget_repair_consistent as trial


class TestConsistent(unittest.TestCase):
    def test_only_cause_coordinates(self):
        x = np.arange(43)[None]
        a = trial.rotate(x, 1)
        np.testing.assert_array_equal(np.flatnonzero(x != a), [15, 16, 17, 31, 32, 33])
        np.testing.assert_array_equal(a[:, 15:18], [[17, 15, 16]])
        np.testing.assert_array_equal(a[:, 31:34], [[33, 31, 32]])
        np.testing.assert_array_equal(trial.rotate(a, 2), x)

    def test_initial_current_and_bad_archive(self):
        x = np.random.default_rng(1).random((6, 2, 8))
        x[:, 0, 4:7] /= 3
        writes = np.stack(trial.risk.repair.run.versions(x))
        i, j = np.array([1, 2, 4]), np.array([2, 2, 0])
        shared = np.column_stack(
            (np.ones((3, 11)), x[i].reshape(3, -1), x[j].reshape(3, -1))
        )
        obs = (None, i, j, shared, None, None)
        variants = trial.aligned(obs, writes)
        for r, v in enumerate(variants):
            np.testing.assert_array_equal(v[:, 11:27], writes[r, i].reshape(3, 16))
            np.testing.assert_array_equal(v[:, 27:], writes[r, j].reshape(3, 16))
        writes[2, 0, 0, 4] = 10.0
        with self.assertRaises(AssertionError):
            trial.aligned(obs, writes)
