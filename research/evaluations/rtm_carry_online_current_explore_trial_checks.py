"""R2245–2250. Independent schedule, forecast isolation and scoring checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_explore_parts as split
import rtm_carry_online_current_explore_trial as trial

seal = trial.seal
frozen = seal.frozen
inputs = frozen.read.data


class ExplorationTrial(unittest.TestCase):
    def test_information_delay(self):
        x = np.zeros((1, 9, 8, 2, 8))
        x[0, :3, 1, 0, 5] = 0.2
        x[0, 3, 7, 0, 5] = 0.3
        flips = np.array([[0, 2, 1, 0, 0, 0, 0, 0, 0]])
        doc = {
            "x": x,
            "steps": np.array([[0, 2, 6, 8, 14, 28, 55, 62]]),
            "flips": flips,
            "base": np.full((1, 9, 64), 0.25),
            "verified": np.full((1, 9, 8, 64), 0.6),
            "cut": 0.2,
            "posterior": np.full((1, 9, 8, 64), 0.9),
            "recovered": np.zeros((1, 9, 64)),
        }
        d = inputs.features(doc)
        np.testing.assert_array_equal(d["choices"][0, :5], [1, 1, 1, 7, -1])
        self.assertFalse(d["use"][0, 1].any())
        self.assertFalse(d["use"][0, 3:].any())
        self.assertFalse(d["use"][0, 0, :4].any())
        self.assertTrue(d["use"][0, 0, 4:].all())
        np.testing.assert_array_equal(d["keep"][0, 1, 4:], 0.6)
        np.testing.assert_array_equal(d["keep"][0, 1, :4], 0.25)
        s = np.zeros((9, 1, 9, 64))
        s[5, 0, 0, 5:] = 1
        s[8, 0, 0, 5:] = -1
        p = frozen.predictions(d, s, [[1, 0.5], [0.5, 0]], 1.0)
        self.assertEqual(p.shape, (13, 1, 9, 64))
        np.testing.assert_array_equal(p[:-1, 0, 1, 4:], 0.6)
        np.testing.assert_array_equal(p[:, 0, 3:], 0.25)
        np.testing.assert_array_equal(p[-1], 0.25)
        np.testing.assert_allclose(p[8:12, 0, 0, 5], [0.25, 0.425, 0.775, 0.95])

    def test_stratified_and_cost(self):
        shape = (128, 9, 64)
        y = np.zeros((128, 64))
        phase = np.broadcast_to(np.arange(64) % 5, y.shape)
        matched = np.arange(128) % 2 == 0
        p = np.ones((13, *shape))
        p[0] = 0.0
        data = {
            "forecast": p,
            "use": np.ones(shape, bool),
            "start": np.zeros(shape[:2], int),
            "choices": np.zeros(shape[:2], int),
            "score": np.zeros(shape),
            "wrong": np.zeros(shape[:2], bool),
        }
        with patch.object(seal, "DRAWS", 80):
            sample = trial.draws(1)
            np.testing.assert_array_equal(sample.reshape(80, 4, 32).sum(-1), 32)
            out = trial.evaluate(data, y, phase, matched, matched, 1)
        self.assertAlmostEqual(out["charged"]["internal"], 0.0001 / 64)
        self.assertAlmostEqual(out["charged"]["none"], 1.0)
        self.assertEqual(
            out["primary"]["direct"]["matchedReturn"]["n"],
            int(((phase == 3) & matched[:, None]).sum()),
        )
        self.assertTrue(all(out["gates"].values()))

    def test_shared_outcome(self):
        a = np.array([[[0.1, 0.3], [0.9, 0.5]]])
        b = np.array([[[0.9, 0.5], [0.1, 0.7]]])
        w = np.array([0.5, 0.5])
        m = np.ones((1, 2), bool)
        v = trial.envelope(a, b, m, w)
        self.assertEqual(v["activeRequests"], 1)
        losses = []
        for y in ([0, 0], [0, 1], [1, 0], [1, 1]):
            losses.append(float((w @ ((b[0] - y) ** 2 - (a[0] - y) ** 2)).mean()))
        np.testing.assert_allclose(v["range"], [min(losses), max(losses)], atol=1e-14)
        self.assertIsNone(trial.envelope(a, b, ~m, w)["range"])

    def test_inconclusive(self):
        def effect(lo):
            return {"n": 10, "mean": 0.1, "bounds": [lo, 0.2]}

        rows = {
            k: {"all": effect(0.1), "matchedReturn": effect(0.1)}
            for k in frozen.NAMES[1:]
        }
        protect = {k: effect(0.1) for k in seal.PROTECT}
        checks = trial.gates(rows, protect)
        self.assertTrue(all(checks.values()))
        rows["direct"]["matchedReturn"] = effect(0)
        rows["arrivalMLPEnd"]["all"] = effect(-0.01)
        protect["novel"]["mean"] = -1e-8
        self.assertFalse(any(trial.gates(rows, protect).values()))
        rows["direct"]["matchedReturn"] = {"n": 0}
        d = trial.decide(
            {
                "usual": {"gates": checks},
                "shifted": {"gates": trial.gates(rows, protect)},
            }
        )
        self.assertIsNone(d["replicated"])
        self.assertIsNone(d["specific"])

    def test_separate_gains(self):
        p = np.array([[[0.8, 0.2, 0.5], [0.4, 0.6, 0.5]]])
        q = np.full_like(p, 0.5)
        w = np.array([0.75, 0.25])
        y = np.array([[1.0, 0.0, 1.0]])
        s = np.array([[[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]]])
        d = split.parts(p, q, s, y, w)
        np.testing.assert_allclose(
            d[:, 0], [[0.1575, -0.0275, 0.0], [-0.0275, 0.1575, 0.0], [0.0, 0.0, 0.0]]
        )
