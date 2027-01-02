"""Invariants for the registered R2654 independent test. No target reads."""

import unittest

import numpy as np
import rtm_carry_online_current_spread_trial as trial

frozen = trial.frozen


class SpreadTrial(unittest.TestCase):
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

    def test_joint(self):
        v = np.linspace(0.98, 1.02, trial.seal.DRAWS)
        entries = [
            (f"{s}/{k}/{other}/{phase}", 1.0, v)
            for _ in range(2)
            for s in frozen.SCHEDULES
            for k in (*frozen.CANDIDATES, "full")
            for other in (trial.PRIMARY if k != "full" else ("local",))
            for phase in trial.TARGETS
        ]
        rows = {
            env: {
                s: {
                    "candidates": {
                        name: {
                            "protect": {key: {"mean": 0} for key in trial.seal.PROTECT}
                        }
                        for name in frozen.CANDIDATES
                    }
                }
                for s in frozen.SCHEDULES
            }
            for env in ["usual", "shifted"]
        }
        report, _ = trial.decide(entries, rows)
        self.assertTrue(all(v["propagation"] for v in report.values()))
        self.assertTrue(report["internal"]["internalAdvantage"])
        label, _, _ = entries[0]
        entries[0] = (label, -1.0, -v)
        rows["usual"]["alarm"]["candidates"]["internal"]["protect"][
            next(iter(trial.seal.PROTECT))
        ]["mean"] = -0.01
        report, _ = trial.decide(entries, rows)
        self.assertFalse(report["internal"]["propagation"])
        self.assertFalse(report["internal"]["internalAdvantage"])
        self.assertTrue(report["full"]["propagation"])
        entries[0] = (label, 0.0, np.zeros_like(v))
        report, _ = trial.decide(entries, rows)
        self.assertTrue(all(v["propagation"] is None for v in report.values()))

    def test_delay(self):
        shape = (1, 9, 4)
        d = {
            "base": np.full((1, 9, 64), 0.25),
            "verified": np.full((*shape, 64), 0.75),
            "steps": np.arange(3, 59, 7)[None, :],
            "flips": np.zeros((1, 9), int),
        }
        stop = np.zeros((1, 9), int)
        x = np.zeros((*shape, 2, 8))
        j = np.zeros(shape, int)
        q = np.full((*shape, 64, 3), 0.25)
        q[..., 5:, :] = [0.5, 0.6, 0.75]
        heads, _ = frozen.fit.load(frozen.LOCK)
        values = {k: np.zeros((*shape, 4)) for k in frozen.NAMES}
        _, alpha, p, _ = frozen.forecast(d, stop, x, j, values, q, heads)
        np.testing.assert_array_equal(p[..., :5], 0.25)
        np.testing.assert_allclose(alpha.sum(-1), 1.0, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(p[frozen.NAMES.index("local"), ..., 5:], 0.5)
        np.testing.assert_array_equal(p[frozen.NAMES.index("full"), ..., 5:], 0.75)
        bad = q.copy()
        bad[..., 1, 0] = 0.75
        with self.assertRaises(AssertionError):
            frozen.forecast(d, stop, x, j, values, bad, heads)


if __name__ == "__main__":
    unittest.main()
