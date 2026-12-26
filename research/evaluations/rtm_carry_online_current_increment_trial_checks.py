"""R3086. Test sign, multiplicity, abstention, masks and matched comparisons."""

import unittest

import numpy as np
import rtm_carry_online_current_increment_trial as trial

frozen = trial.frozen


class ConditionalTrial(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(trial.seal.SEEDS, (308601, 308602))
        self.assertEqual(len(frozen.NAMES), 13)
        self.assertEqual(len(set(frozen.NAMES)), 13)
        for k in frozen.CANDIDATES:
            self.assertEqual(
                trial.controls(k),
                ("noExtra", "direct", "mixed", "mlp64", k + "-fast"),
            )
        sample = trial.previous.draws(trial.seal.SEEDS[0])
        np.testing.assert_array_equal(sample.reshape(-1, 4, 32).sum(-1), 32)
        self.assertFalse(
            np.array_equal(sample, trial.previous.draws(trial.seal.SEEDS[1]))
        )

    def test_decision(self):
        v = np.linspace(0.98, 1.02, trial.seal.DRAWS)
        tests = [
            (f"{s}/{k}/{other}/{phase}", 1.0, v)
            for _ in range(2)
            for s in frozen.SCHEDULES
            for k in frozen.CANDIDATES
            for other in trial.controls(k)
            for phase in trial.TARGETS
        ]
        rows = {
            env: {
                s: {
                    "candidates": {
                        k: {"protect": {p: {"mean": 0} for p in trial.seal.PROTECT}}
                        for k in frozen.CANDIDATES
                    }
                }
                for s in frozen.SCHEDULES
            }
            for env in ("usual", "shifted")
        }
        decisions, main = trial.decide(tests, rows)
        self.assertEqual(len(main["contrasts"]), 160)
        self.assertTrue(
            all(
                a["linearMeanWins"] == 8 and a["linearAllLowerPositive"]
                for a in decisions.values()
            )
        )
        self.assertTrue(all(v["internalAdvantage"] for v in decisions.values()))
        fault = rows["shifted"]["fourth"]["candidates"]["2B"]["protect"]["fault"]
        fault["mean"] = -1e-12
        d, _ = trial.decide(tests, rows)
        self.assertFalse(d["2B"]["internalAdvantage"])
        self.assertTrue(d["0.8B"]["internalAdvantage"])
        fault["mean"] = None
        self.assertIsNone(trial.decide(tests, rows)[0]["2B"]["internalAdvantage"])
        tests[-1] = (tests[-1][0], 0.0, np.zeros_like(v))
        self.assertIsNone(trial.decide(tests, rows)[1]["critical"])
        tests[-1] = (tests[-1][0], None, None)
        self.assertIsNone(trial.decide(tests, rows)[1]["critical"])

    def test_forecast_scoring(self):
        y = np.zeros((128, 64))
        phase = np.broadcast_to(np.arange(64) % 5, y.shape)
        matched = np.arange(128) % 2 == 0
        a = np.full((2, len(trial.NAMES), 128, 9, 64), 0.5)
        a[:, trial.NAMES.index("0.8B"), matched, :, :] = 0.25
        rows, tests = trial.evaluate(
            {"forecast": a},
            slice(None),
            y,
            phase,
            matched,
            ~matched,
            trial.seal.SEEDS[0],
        )
        self.assertEqual(len(tests), 80)
        row = rows["alarm"]["candidates"]["0.8B"]
        self.assertAlmostEqual(row["gains"]["direct"]["all"]["mean"], 0.09375)
        self.assertAlmostEqual(row["gains"]["noExtra"]["matchedReturn"]["mean"], 0.1875)
        self.assertEqual(row["protect"]["novel"]["mean"], 0.0)
        self.assertAlmostEqual(row["protect"]["fault"]["mean"], 0.09375)


if __name__ == "__main__":
    unittest.main()
