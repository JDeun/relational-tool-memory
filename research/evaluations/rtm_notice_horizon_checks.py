"""R810. Test the mass identities, candidate timing and cross-fit boundaries."""

import unittest

import numpy as np
import rtm_notice_horizon_audit as trial


class HorizonChecks(unittest.TestCase):
    def test_joint_marginals(self):
        rng = np.random.default_rng(81001)
        a, c, r, h = rng.random((4, 1024))
        h = 0.15 + 0.7 * h
        match = rng.random(1024) < 0.5
        x = trial.task.joint(a, c, r, h, match).reshape(-1, 2, 2, 2, 2)
        p = trial.lm.cue.update(r, np.where(match, h, 1 - h))
        np.testing.assert_allclose(x[:, 1].sum((1, 2, 3)), match, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x[:, :, :, 1, :].sum((1, 2, 3)), p, rtol=0, atol=1e-12)
        np.testing.assert_allclose(x[:, :, :, :, 1].sum((1, 2, 3)), c + p * (a - c), rtol=0, atol=1e-12)

    def test_no_future_history(self):
        x = np.random.default_rng(81002).random((32, 2, 64, 4))
        for run in trial.task.runs:
            base = trial.task.examples(run, x)
            modified = x.copy()
            modified[:, :, 1:-1] = 0
            np.testing.assert_array_equal(base, trial.task.examples(run, modified))
            modified[:, :, -1] = 0
            np.testing.assert_array_equal(base[:, 0], trial.task.examples(run, modified)[:, 0])

    def test_verified_source_selects_correct_path(self):
        a = np.array([[0.8, 0.3], [0.7, 0.2]])
        c = np.array([[0.4, 0.1], [0.9, 0.6]])
        labels = np.array([[1, 0], [1, 0]])
        swap = np.array([False, True])
        actual = trial.checked_loss(a, c, swap, labels)
        np.testing.assert_allclose(actual, [[0.04, 0.09], [0.01, 0.36]], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(actual, trial.checked_loss(c, a, ~swap, labels))

    def test_regression(self):
        rng = np.random.default_rng(81003)
        train = rng.normal(size=(10, 8, 4, 16))
        test = rng.normal(size=(20, 8, 4, 16))
        change = rng.normal(size=(10, 8, 4, 8))
        values = trial.scores(train, change, test)
        shifted = trial.scores(train, change + 1, test)
        np.testing.assert_allclose(values + 1, shifted, rtol=0, atol=1e-12)
        off = trial.scores(train, change, 0 * test)
        np.testing.assert_array_equal(trial.check.choose(off), np.full_like(off, 0.25))


if __name__ == "__main__":
    unittest.main()
