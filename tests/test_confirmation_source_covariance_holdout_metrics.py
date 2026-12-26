import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout_metrics as metrics

PRIOR = np.array([0.2, 0.3, 0.5])


def sample(n=120, hours=12):
    i = np.arange(n)
    v = {
        "ids": i + 1,
        "pr": i % 2 == 1,
        "start": (i * hours // n) * 3600 + i * 2,
        "duration": np.ones(n, dtype=int),
        "x": np.zeros((n, 2, 8)),
        "y": 1 + i % 2,
        "recent": np.tile([0, 0, 1, 2], (n, 1)),
    }
    state = metrics.cv.memory(
        v["x"].reshape(n, 16), v["y"], metrics.cv.history(v), PRIOR
    )
    state["restored"] = state["relation"].copy()
    p = np.broadcast_to(state["base"][:, None, None, None], (n, 2, 3, 8, 3)).copy()
    p[..., 0, :] = (np.eye(3)[v["y"]][:, None, None] + 0.0001) / 1.0003
    p[..., -1, :] = p[..., 0, :]
    return v, np.log(p), state, PRIOR


class HoldoutMetrics(unittest.TestCase):
    def test_direct_controls_and_eligibility(self):
        doc, data = metrics.evaluate(*sample())
        json.dumps(doc, allow_nan=False)
        self.assertEqual(doc["count"], 6)
        self.assertTrue(doc["passed"])
        self.assertEqual(doc["sameTypeFallbacks"], 2)
        self.assertEqual(data["means"].shape, (2, 3, 11, 6))
        self.assertEqual(data["interval"].shape, (2, 3, 10, 2))
        p = data["forecasts"][:, 1, 2]
        np.testing.assert_allclose(p[0, -2], np.array([3, 2, 2]) / 7)
        np.testing.assert_array_equal(p[:2, -1], data["base"][:2])
        np.testing.assert_allclose(p[2, -1], (4 * PRIOR + [0, 1, 0]) / 5)
        np.testing.assert_allclose(p[-1, -1], (4 * PRIOR + [0, 0, 16]) / 20)
        np.testing.assert_allclose(
            doc["averageLoss"], data["values"][..., 0].mean((0, 1, 2))
        )

    def test_minimum_sample_and_hours(self):
        for n, hours in ((99, 12), (100, 11), (100, 12)):
            doc, _ = metrics.evaluate(*sample(n, hours))
            self.assertEqual(doc["originalCount"], 6)
            self.assertEqual(doc["eligible"], n == 100 and hours == 12)
            self.assertEqual(doc["passed"], doc["eligible"])

    def test_same_type_and_recovery_can_veto(self):
        v, logits, state, prior = sample()
        _, data = metrics.evaluate(v, logits, state, prior)
        logits[:, 0, 1, 0] = np.log(data["forecasts"][:, 0, 1, -1])
        logits[:, 0, 1, -1] = logits[:, 0, 1, 0]
        logits[0, 1, 0, -1, 0] += 1
        doc, data = metrics.evaluate(v, logits, state, prior)
        self.assertEqual(doc["originalCount"], 5)
        self.assertEqual(doc["count"], 4)
        self.assertFalse(data["wins"][0, 1, -1])
        self.assertFalse(doc["restorationPassed"])

    def test_misaligned_inputs(self):
        v, logits, state, prior = sample(4)
        state["restored"][0, 0, 1] = 1
        with self.assertRaises(AssertionError):
            metrics.evaluate(v, logits, state, prior)
        v["recent"][0, 0] = -1
        with self.assertRaises(ValueError):
            metrics.evaluate(v, logits, state, prior)
