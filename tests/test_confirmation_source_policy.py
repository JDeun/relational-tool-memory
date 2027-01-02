import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_policy as m
import rtm_carry_online_budget_confirmation_source_stream as stream


class StreamPolicy(unittest.TestCase):
    def setUp(self):
        self.data = {
            "grid": np.array([[0, 4, 3], [4, 0, 3]]),
            "joint": np.array(
                [
                    [[0.15, 0.05], [0.10, 0.05], [0.03, 0.02]],
                    [[0.03, 0.17], [0.08, 0.12], [0.01, 0.19]],
                ]
            ),
            "cost": 0.0015,
            "q": np.array([0.4, 0.1]),
        }
        self.probs = np.array([[0.5, 0.7, 0.2, 0.1], [0.99, 0.2, 0.2, 0.6]])

    def test_control_fits_observations_without_evaluation_labels(self):
        # Segment paths are HHH, HLL and LLH respectively.
        data = {
            "grid": self.data["grid"],
            "train_m": np.array([[[8, 12, 24]]]),
            "train_timing": np.array([[[0, 1, 2]]]),
            "train_current": np.array([[[1, 0, 1]]]),
            "train_counts": np.array([[[[2, 3, 6], [4, 0, 1], [3, 6, 20]]]]),
        }
        q, probs = m.controls(data, 0)
        np.testing.assert_array_equal(q, [10.5 / 73, 35.5 / 61])
        self.assertNotEqual(probs[0, 0], probs[1, 0])
        np.testing.assert_allclose(probs[:, 1:].sum(1), 1)
        data["train_m"][0, 0, 0] = 16
        with self.assertRaises(ValueError):
            m.controls(data, 0)

    def test_enumerate_class_timing_reply_with_misspecified_estimates(self):
        learned = np.array([0.1, 0.3])
        s, trace = m.score(self.probs, learned, self.data)
        self.assertEqual(s, json.loads(json.dumps(s, allow_nan=False)))
        np.testing.assert_array_equal(trace[:, 1], [1, 0])
        self.assertAlmostEqual(s["probeMass"], 0.4)
        totals = np.zeros(6)
        by = np.zeros((3, 4))
        for (r, t, c), w in np.ndenumerate(self.data["joint"]):
            p = self.probs[r, 0]
            timing = self.probs[r, 1:]
            loss = (p - c) ** 2
            tm = ((timing - np.eye(3)[t]) ** 2).sum()
            correct = timing.argmax() == t
            by[t] += w * np.array([1, loss, tm, correct])
            for b in (0, 1):
                rate = learned if b else 1 - learned
                after = p * rate[1] / ((1 - p) * rate[0] + p * rate[1])
                self.assertAlmostEqual(trace[r, b + 2], after)
                risk = (after - c) ** 2
                actual = self.data["q"][c]
                mass = w * (actual if b else 1 - actual)
                totals += mass * np.array(
                    [
                        loss,
                        tm,
                        correct,
                        risk,
                        risk if r == 0 else loss,
                        0.4 * risk + 0.6 * loss,
                    ]
                )
        fields = (
            "current",
            "timing",
            "modeAccuracy",
            "alwaysBrier",
            "selectedBrier",
            "randomBrier",
        )
        np.testing.assert_allclose([s[k] for k in fields], totals)
        for summary, row in zip(s["byTiming"], by, strict=True):
            np.testing.assert_allclose(
                [summary[k] for k in fields[:3]], row[1:] / row[0]
            )
        self.assertAlmostEqual(s["alwaysWithCost"], totals[3] + 0.0015)
        self.assertAlmostEqual(s["selectedWithCost"], totals[4] + 0.4 * 0.0015)
        self.assertAlmostEqual(s["randomWithCost"], totals[5] + 0.4 * 0.0015)
        self.assertAlmostEqual(s["gainVsNoProbe"], totals[0] - s["selectedWithCost"])
        self.assertAlmostEqual(s["gainVsRandom"], totals[5] - totals[4])
        self.assertEqual(s["examples"]["0,4,3"], self.probs[0].tolist())
        self.assertEqual(s["examples"]["4,0,3"], self.probs[1].tolist())

    def test_tied_gain_retains_no_probe(self):
        s, trace = m.score(self.probs, [0.25, 0.75], self.data | {"cost": 0.0625})
        self.assertEqual(trace[0, 0], 0.0625)
        self.assertEqual(s["probeCells"], 0)
        self.assertEqual(s["gainVsNoProbe"], 0.0)

    def test_exact_policy_and_three_fitted_controls(self):
        ref = json.loads(stream.DEST.read_text())
        with np.load(stream.RAW) as data:
            exact, trace = m.oracle(data)
            self.assertEqual(trace.shape, (4913, 4))
            for key, value in ref["risk"]["exact"].items():
                self.assertAlmostEqual(
                    exact["current" if key == "brier" else key], value
                )
            self.assertAlmostEqual(exact["timing"], ref["timing"]["exact"])
            for i in range(3):
                rates, p = m.controls(data, i)
                self.assertEqual(p.shape, (4913, 4))
                s, _ = m.score(p, rates, data)
                for field in ("current", "timing", "selectedWithCost"):
                    self.assertGreaterEqual(s[field], exact[field] - 1e-13)

    def test_reject_invalid_inputs(self):
        for q in ([0, 0.2], [0.1], [0.2, 1], [0.2, np.nan]):
            with self.assertRaises(ValueError):
                m.score(self.probs, q, self.data)
        with self.assertRaises(ValueError):
            m.score(0.5 * self.probs, [0.2, 0.3], self.data)
        with self.assertRaises(ValueError):
            m.score(
                self.probs, [0.2, 0.3], self.data | {"joint": 0.5 * self.data["joint"]}
            )
