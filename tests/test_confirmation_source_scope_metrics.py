import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_metrics as metrics


def sample():
    policy, cause, instance = np.array(list(np.ndindex(64, 4, 8))).T
    target = np.column_stack((cause % 2, instance % 2))
    p = np.repeat(target[:, None, :], 6, axis=1).astype(float)
    p[:, 2] = 0.5
    p[:, 3] = 1 - target
    return [p, target, cause, policy, cause.copy(), np.zeros(2048), cause % 3]


class ScopeMetrics(unittest.TestCase):
    def test_cost_per_episode_and_ties(self):
        args = sample()
        args[5][:] = 1e-7
        doc, raw = metrics.evaluate(*args)
        json.dumps(doc, allow_nan=False)
        self.assertTrue(doc["passed"])
        self.assertEqual(doc["maxProbes"], 2)
        self.assertEqual(doc["correctCauses"], 2048)
        np.testing.assert_array_equal(raw["counts"], 8)
        np.testing.assert_array_equal(raw["confusion"], 512 * np.eye(4))
        self.assertEqual(raw["values"].shape, (2048, 6, 4))
        np.testing.assert_allclose(raw["means"][0], [0, 1, 0.015, 0.75])
        np.testing.assert_allclose(raw["means"][1], [0, 1, 0, 0])
        np.testing.assert_allclose(raw["means"][2], [0.25, 0.5, 0.265, 0.75])
        np.testing.assert_allclose(raw["byCause"][2, 3], [1, 0, 1.04, 2])
        np.testing.assert_allclose(raw["byCause"][2, 1], [0, 1, 0, 0])
        np.testing.assert_allclose(raw["difference"], [-0.015, 0.25, 1, 0, 0])
        np.testing.assert_allclose(raw["interval"][:, 0], raw["difference"])
        np.testing.assert_allclose(raw["interval"][:, 1], raw["difference"])

    def test_single_output_tie_and_one_wrong_cause(self):
        args = sample()
        args[0][0, 4, 0] = 0.5
        args[4][0] = 1
        doc, raw = metrics.evaluate(*args)
        np.testing.assert_array_equal(raw["values"][0, 4], [0.125, 0.75, 0.125, 0])
        self.assertEqual(raw["confusion"][0, 1], 1)
        self.assertFalse(doc["passMechanism"])
        self.assertFalse(doc["passed"])
        args[4][0] = 0
        args[5][5] = np.nextafter(1e-7, 1)
        doc, _ = metrics.evaluate(*args)
        self.assertTrue(doc["passMechanism"])
        self.assertFalse(doc["passCorrection"])
        self.assertFalse(doc["passed"])

    def test_resample_policies_not_episodes(self):
        args = sample()
        args[0][:, 2] = args[1]
        args[0][:64, 2] = 1 - args[1][:64]
        rng = np.random.default_rng(8)
        shuffle = rng.permutation(2048)
        doc, raw = metrics.evaluate(*(a[shuffle] for a in args))
        draws = np.random.default_rng(574500).integers(64, size=(5000, 64))
        reference = (draws < 2).mean(axis=1)
        np.testing.assert_array_equal(raw["bootstrap"][:, 1], reference)
        np.testing.assert_allclose(
            raw["interval"][1], np.percentile(reference, [2.5, 97.5])
        )
        self.assertGreater(raw["difference"][1], 0.001)
        self.assertEqual(raw["interval"][1, 0], 0)
        self.assertFalse(doc["beatsAll"])
        self.assertTrue(doc["beatsNoRelation"])
        self.assertFalse(doc["passed"])

    def test_margin_and_positive_lower_bound_are_both_required(self):
        args = sample()
        args[0][:, 3] = 0.98 * args[1] + 0.02 * (1 - args[1])
        doc, raw = metrics.evaluate(*args)
        self.assertTrue(doc["beatsAll"])
        self.assertGreater(raw["interval"][2, 0], 0)
        self.assertLess(raw["difference"][2], 0.001)
        self.assertFalse(doc["beatsNoRelation"])
        self.assertFalse(doc["passed"])

    def test_reject_malformed_or_unbalanced_design(self):
        for key, value in [
            (0, np.nan),
            (0, 1.1),
            (1, 2),
            (2, 1),
            (3, 1),
            (4, 4),
            (5, -1),
            (6, 3),
        ]:
            args = sample()
            args[key][0] = value
            with self.assertRaises(ValueError):
                metrics.evaluate(*args)
        args = sample()
        args[2][0], args[2][40] = 1, 0
        # Policy and cause marginals are balanced but their joint cells are not.
        with self.assertRaises(ValueError):
            metrics.evaluate(*args)
        with self.assertRaises(ValueError):
            metrics.evaluate(*(x[:-1] for x in sample()))
