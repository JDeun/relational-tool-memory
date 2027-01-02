import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_trust as trust


def synthetic(n=60):
    use = np.arange(n) % 2 == 0
    obs = np.zeros((n, 16))
    obs[:, 4] = np.where(use, 30, 31)
    x = np.zeros((n, 2, 8))
    x[:, 1, 4] = np.where(np.arange(n) % 3 == 0, -1, 1)
    x[:, 1, 5] = x[:, 1, 4] * 0.5
    p = np.empty((n, 2, 3, len(trust.ARMS), 3))
    p[:] = [0, 0.5, 0.5]
    p[..., 0, :] = [0, 1, 0]
    p[..., trust.ARMS.index("recent"), :] = [0, 0.75, 0.25]
    fallback = np.broadcast_to([0.0, 0, 1], (n, 3, 3)).copy()
    return {
        "observations": obs,
        "x": x,
        "start": (np.arange(n) // 2) * 3600,
        "y": np.where(use, 1, 2),
        "probs": p,
        "fallback": fallback,
    }


class Trust(unittest.TestCase):
    def test_select_weights_by_arm_and_first_tie(self):
        v = synthetic()
        v["probs"][..., 1, :] = [0, 0, 1]
        choice = trust.choose(30, v)
        self.assertEqual(choice["weights"][:2], [0.5, 0.0])
        self.assertEqual(choice["selected"], "recent")
        self.assertEqual(choice["validationLoss"][5][0], 0.25)
        self.assertEqual(choice["gatedLoss"][0], 0)
        self.assertEqual(choice["gatedLoss"][trust.ARMS.index("recent")], 0.03125)
        v["probs"][:] = [0, 0, 1]
        choice = trust.choose(30, v)
        self.assertEqual(choice["weights"], [0] * len(trust.ARMS))
        self.assertEqual(choice["selected"], "direct")
        json.dumps(choice, allow_nan=False)

    def test_crossover_and_required_controls(self):
        v, t = synthetic(), synthetic()
        doc, raw = trust.summarize(30, v, t, "linear")
        self.assertEqual(doc["choices"], trust.choose(30, v))
        self.assertEqual(doc["groupCounts"], [30, 30])
        self.assertEqual(doc["groupHours"], [30, 30])
        self.assertTrue(doc["eligible"])
        self.assertTrue(doc["passCrossover"])
        self.assertTrue(doc["passPractical"])
        self.assertTrue(doc["passUnique"])
        self.assertIn("linear", doc["required"])
        self.assertIn("recent", doc["required"])
        np.testing.assert_array_equal(raw["groupDifference"][:, 0, 0, 0], [1, -1])
        np.testing.assert_array_equal(raw["difference"][0, 0, 0], [0.5, 0.5, 0.25, 0])
        np.testing.assert_array_equal(raw["values"][:, :, :, 0, 3, 0], 0)
        self.assertTrue(all(np.isfinite(a).all() for a in raw.values()))
        json.dumps(doc, allow_nan=False)
        # One failed seed against the validation-selected arm vetoes uniqueness.
        t["probs"][:, 1, 2, trust.ARMS.index("recent")] = [0, 1, 0]
        modified, result = trust.summarize(30, v, t, "linear")
        self.assertEqual(modified["choices"], doc["choices"])
        self.assertFalse(modified["passUnique"])
        self.assertFalse(result["unique"][1, 2])
        self.assertEqual(result["unique"].sum(), 5)

    def test_cohort_rule_fallback_seed_broadcast_and_fresh_actions(self):
        v, t = synthetic(), synthetic(6)
        t["observations"][:, 4] = [30, 30, 30, 31, 1, 30]
        t["x"][:, 1, 4] = [1, -1, 1, -1, -1, 1]
        t["x"][:, 1, 5] = [0, 0, -0.5, -1, 1, 1]
        t["fallback"][:, 1] = [0.5, 0, 0.5]
        t["probs"][..., 0, :] = [0.5, 0.5, 0]
        doc, raw = trust.summarize(30, v, t, "direct")
        np.testing.assert_array_equal(
            raw["use"], [True, True, False, False, False, True]
        )
        np.testing.assert_array_equal(raw["gated"][2, 1, 1, 0], [0.5, 0, 0.5])
        np.testing.assert_array_equal(raw["gated"][2, 1, 0, 0], [0, 0, 1])
        np.testing.assert_array_equal(raw["fixed"][2, 1, 0, 0], [0.25, 0.25, 0.5])
        np.testing.assert_array_equal(raw["values"][2, 1, 0, 0, :, 3], [0, 0, 1, 0])
        self.assertFalse(doc["eligible"])
        self.assertFalse(raw["passed"].any())

    def test_missing_group_and_too_few_hours(self):
        v, t = synthetic(), synthetic()
        t["start"][:] = 0
        doc, _ = trust.summarize(30, v, t, "direct")
        self.assertFalse(doc["eligible"])
        self.assertFalse(doc["passCrossover"])
        t["observations"][:, 4] = 31
        doc, raw = trust.summarize(30, v, t, "direct")
        self.assertEqual(doc["groupCounts"], [0, 60])
        self.assertFalse(doc["eligible"])
        self.assertFalse(raw["practical"].any())
        self.assertTrue(all(np.isfinite(a).all() for a in raw.values()))
        json.dumps(doc, allow_nan=False)

    def test_bad_shapes_and_nonfinite(self):
        v = synthetic()
        for bad in (-1, True, np.inf, np.nan):
            with self.assertRaises(ValueError):
                trust.choose(bad, v)
        with self.assertRaises(ValueError):
            trust.summarize(30, v, v, "hidden")
        for key in v:
            with self.assertRaises(ValueError):
                trust.choose(30, {**v, key: v[key][:-1]})
        for key in ("probs", "fallback", "observations", "x"):
            with self.assertRaises(ValueError):
                trust.choose(30, {**v, key: np.full_like(v[key], np.nan)})
