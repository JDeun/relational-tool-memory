"""Invariants for the registered R2739 independent test. No target reads."""

import unittest

import numpy as np
import rtm_carry_online_current_boundary_trial as trial

frozen = trial.frozen


class BoundaryTrial(unittest.TestCase):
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
            for k in (*frozen.CANDIDATES, "sameOnly")
            for other in (trial.PRIMARY if k != "sameOnly" else ("full",))
            for phase in trial.TARGETS
        ]
        rows = {
            env: {
                s: {
                    "candidates": {
                        name: {
                            "protect": {key: {"mean": 0} for key in trial.seal.PROTECT}
                        }
                        for name in (*frozen.CANDIDATES, "sameOnly", "neutral")
                    }
                }
                for s in frozen.SCHEDULES
            }
            for env in ["usual", "shifted"]
        }
        aux = [
            (f"{s}/neutral/{other}/{phase}", 1.0, v)
            for _ in range(2)
            for s in frozen.SCHEDULES
            for other in trial.NEUTRAL
            for phase in trial.TARGETS
        ]
        report, _, _ = trial.decide(entries, aux, rows)
        self.assertTrue(report["neutral"]["alarm"])
        self.assertTrue(report["internal"]["internalAdvantage"])
        self.assertTrue(report["sameOnly"]["recovery"])
        rows["usual"]["alarm"]["candidates"]["internal"]["protect"]["change"][
            "mean"
        ] = -0.01
        report, _, _ = trial.decide(entries, aux, rows)
        self.assertFalse(report["internal"]["internalAdvantage"])
        self.assertTrue(report["internal"]["recovery"])
        entries[0] = (entries[0][0], 0.0, np.zeros_like(v))
        report, _, _ = trial.decide(entries, aux, rows)
        self.assertIsNone(report["internal"]["recovery"])
        self.assertTrue(report["neutral"]["alarm"])
        aux[0] = (aux[0][0], None, None)
        self.assertIsNone(trial.decide(entries, aux, rows)[0]["neutral"]["alarm"])

    def test_family_order(self):
        rng = np.random.default_rng(273901)
        doc = {"forecast": rng.uniform(size=(2, 23, 128, 9, 64))}
        from unittest.mock import patch

        with patch.object(trial, "draws", return_value=np.ones((3, 128))):
            _, a, b = trial.evaluate(
                doc,
                slice(None),
                np.zeros((128, 64)),
                np.tile(np.arange(64) % 5, (128, 1)),
                np.ones(128, bool),
                np.ones(128, bool),
                123,
            )
        self.assertEqual(len(a), 68)
        self.assertEqual(len(b), 16)
        trial.family(
            a + a,
            {**dict.fromkeys(frozen.CANDIDATES, trial.PRIMARY), "sameOnly": ("full",)},
        )
        trial.family(b + b, {"neutral": trial.NEUTRAL})

    def test_delay(self):
        shape = (1, 9, 4)
        d = {
            "base": np.full((1, 9, 64), 0.25),
            "verified": np.full((1, 9, 8, 64), 0.75),
            "steps": np.arange(3, 59, 7)[None, :],
            "flips": np.zeros((1, 9), int),
        }
        stop = np.zeros((1, 9), int)
        x = np.zeros((*shape, 2, 8))
        j = np.zeros(shape, int)
        q = np.zeros((*shape, 64, 4))
        q[..., 5:, :] = [0.5, 0.1, 0.5, 0.4]
        heads = {
            k: np.zeros((3, 5, 14))
            for k in frozen.NAMES
            if k
            not in (
                "full",
                "none",
                "sameOnly",
                "massOnly",
                "conditionalOnly",
                "differentOnly",
            )
        }
        values = {k: np.zeros((*shape, 4)) for k in frozen.NAMES}
        _, alpha, p, _ = frozen.forecast(d, stop, x, j, values, q, heads)
        np.testing.assert_array_equal(p[..., :5], 0.25)
        np.testing.assert_allclose(alpha[..., 5:, :], 0.5, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(p[frozen.NAMES.index("internal"), ..., 5:], 0.5)
        np.testing.assert_array_equal(p[frozen.NAMES.index("full"), ..., 5:], 0.75)
        bad = q.copy()
        bad[..., 1, 0] = 0.75
        with self.assertRaises(AssertionError):
            frozen.forecast(d, stop, x, j, values, bad, heads)


if __name__ == "__main__":
    unittest.main()
