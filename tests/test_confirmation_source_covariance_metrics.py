import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_metrics as metrics

INDEX = metrics.ARMS.index


def sample(n=120):
    rows = np.arange(n)
    base = np.broadcast_to([0.001, 0.499, 0.5], (n, 3)).copy()
    recent = np.broadcast_to([0.001, 0.599, 0.4], (n, 3)).copy()
    originals = np.broadcast_to(base[:, None, None, None, :], (n, 2, 3, 16, 3)).copy()
    originals[..., metrics.score.ARMS.index("recent"), :] = recent[:, None, None, :]
    v = {
        "start": (rows // 6) * 3600 + rows % 6,
        "ids": rows + 1,
        "y": 1 + rows % 2,
        "base": base,
        "probs": originals,
    }
    p = np.broadcast_to(base[:, None, None, None, :], (n, 2, 3, 8, 3)).copy()
    p[::2, :, :, 0] = [0.001, 0.949, 0.05]
    p[1::2, :, :, 0] = [0.001, 0.049, 0.95]
    p[..., INDEX("restored"), :] = p[..., 0, :]
    raw = np.broadcast_to([0.001, 0.399, 0.6], (n, 3)).copy()
    return v, np.log(p), raw


class CovarianceMetrics(unittest.TestCase):
    def test_all_eight_controls_and_recovery(self):
        v, logits, raw = sample()
        doc, data = metrics.evaluate(v, logits, raw)
        json.dumps(doc, allow_nan=False)
        self.assertEqual(len(metrics.REQUIRED), 8)
        self.assertTrue(doc["passed"])
        self.assertEqual(doc["count"], 6)
        self.assertEqual(doc["changed"], 720)
        self.assertEqual(doc["restoredError"], 0)
        self.assertEqual(data["interval"].shape, (2, 3, 9, 2))
        self.assertEqual(data["values"].shape, (120, 2, 3, 10, 6))
        np.testing.assert_allclose(data["means"][:, :, 0, 0], 0.05**2)
        np.testing.assert_allclose(data["difference"][..., INDEX("off") - 1], 0.2475)
        np.testing.assert_array_equal(
            data["forecasts"][:, 0, 1, INDEX("off")], v["base"]
        )
        np.testing.assert_array_equal(data["forecasts"][:, 1, 2, INDEX("raw")], raw)
        np.testing.assert_array_equal(
            data["forecasts"][:, 0, 0, INDEX("recent")],
            v["probs"][:, 0, 0, metrics.score.ARMS.index("recent")],
        )
        self.assertFalse(data["wins"][..., INDEX("restored") - 1].any())

    def test_hour_resampling_and_one_seed_shortfall(self):
        v, logits, raw = sample()
        j = INDEX("product")
        logits[6:, 0, 2, j] = logits[6:, 0, 2, 0]
        doc, data = metrics.evaluate(v, logits, raw)
        self.assertEqual(doc["count"], 5)
        self.assertFalse(data["passes"][0, 2])
        self.assertGreater(data["difference"][0, 2, j - 1], 0.001)
        self.assertEqual(data["interval"][0, 2, j - 1, 0], 0)
        draws = np.random.default_rng(573200).integers(20, size=(5000, 20))
        expected = (draws == 0).mean(axis=1) * 0.2475
        np.testing.assert_allclose(
            data["interval"][0, 2, j - 1], np.percentile(expected, [2.5, 97.5])
        )

    def test_uses_actual_restored_scores_and_actions(self):
        v, logits, raw = sample()
        logits[0, 0, 0, INDEX("restored")] = np.log([0.5, 0.1, 0.4])
        doc, data = metrics.evaluate(v, logits, raw)
        self.assertFalse(doc["restorationPassed"])
        self.assertEqual(data["restoredMismatches"][0, 0], 1)
        self.assertGreater(doc["restoredError"], 1e-8)
        self.assertTrue(data["comparisonPasses"].all())
        self.assertEqual(doc["count"], 5)
        self.assertAlmostEqual(
            data["values"][0, 0, 0, INDEX("restored"), 0], 0.8**2 + 0.02
        )

    def test_no_room_no_change_or_no_rows(self):
        v, logits, _ = sample()
        logits[..., INDEX("rotated"), :] = logits[..., 0, :]
        doc, data = metrics.evaluate(v, logits, np.eye(3)[v["y"]])
        self.assertEqual(doc["count"], 0)
        self.assertEqual(doc["changed"], 0)
        self.assertTrue(data["noRoom"].all())
        doc, data = metrics.evaluate(*sample(0))
        self.assertTrue(doc["empty"])
        self.assertFalse(doc["passed"])
        self.assertNotIn("interval", data)

    def test_invalid_or_unmatched_probabilities(self):
        v, logits, raw = sample(6)
        for wrong in (logits[:, 0], logits.astype(np.float32), logits + np.nan):
            with self.assertRaises(ValueError):
                metrics.evaluate(v, wrong, raw)
        with self.assertRaises(ValueError):
            metrics.evaluate(v, logits, raw * 0.5)
        logits[..., INDEX("off"), 0] = 0
        with self.assertRaises(AssertionError):
            metrics.evaluate(v, logits, raw)
