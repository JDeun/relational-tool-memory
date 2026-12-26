"""Invariants for the registered R2550 independent test. No target reads."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_trial as trial

frozen = trial.frozen


class PoolTrial(unittest.TestCase):
    def test_draws(self):
        sample = trial.draws(trial.seal.SEEDS[0])
        np.testing.assert_array_equal(sample.reshape(-1, 4, 32).sum(-1), 32)
        self.assertFalse(np.array_equal(sample, trial.draws(trial.seal.SEEDS[1])))

    def test_effect(self):
        sample = np.array([[2, 0], [1, 1], [0, 2]])
        mask = np.array([[True, True], [True, False]])
        delta = np.array([[1, 2], [3, 90]])
        row, values = trial.effect(delta, mask, sample)
        self.assertEqual(row["mean"], 2)
        np.testing.assert_array_equal(values, [1.5, 2, 3])
        mask[1] = False
        row, values = trial.effect(delta, mask, sample)
        self.assertIsNone(values)
        self.assertEqual(row["valid"], 2)
        self.assertIsNone(trial.effect(delta, mask & False, sample)[0]["mean"])

    def test_all_four(self):
        v = np.linspace(0.98, 1.02, trial.seal.DRAWS)
        tests = [
            (k, s, 1.0, v)
            for _ in range(2)
            for s in frozen.SCHEDULES
            for k in frozen.CANDIDATES
        ]
        self.assertTrue(all(trial.decide(tests)[0].values()))
        k, s, _, _ = tests[-1]
        tests[-1] = (k, s, -1.0, -v)
        result, _ = trial.decide(tests)
        self.assertEqual(sum(result.values()), 3)
        self.assertFalse(result[k])
        tests[-1] = (k, s, 1.0, np.ones_like(v))
        self.assertTrue(all(x is None for x in trial.decide(tests)[0].values()))

    def test_delay(self):
        baseline, models = frozen.pooling.material(frozen.LOCK)
        shape = (1, 9, 4)
        d = {
            "base": np.full((1, 9, 64), 0.25),
            "verified": np.full((*shape, 64), 0.75),
            "steps": np.arange(3, 59, 7)[None, :],
            "flips": np.zeros((1, 9), int),
            "state": np.zeros((1, 9, 64, 3)),
        }
        stop = np.zeros((1, 9), int)
        x = np.zeros((*shape, 2, 8))
        j = np.zeros(shape, int)
        values = {k: np.zeros((*shape, 4)) for k in frozen.NAMES}
        _, a, p, err = frozen.forecast(d, stop, x, j, values, baseline, models)
        np.testing.assert_array_equal(a[..., :5], 0.0)
        np.testing.assert_array_equal(p[..., :5], 0.25)
        np.testing.assert_array_equal(p[frozen.NAMES.index("full"), ..., 5:], 0.75)
        np.testing.assert_array_equal(err, 0.0)
        j[0, 1, 0] = 1
        with self.assertRaises(AssertionError):
            frozen.forecast(d, stop, x, j, values, baseline, models)


if __name__ == "__main__":
    unittest.main()
