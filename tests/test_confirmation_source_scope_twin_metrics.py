import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_scope_twin_metrics as metrics

ARM = metrics.ARMS.index
CONTROL = metrics.CONTROLS.index


def sample():
    bits, s, axis, cause, exception = np.array(list(np.ndindex(64, 4, 2, 4, 2))).T
    layout = np.column_stack((s, axis))
    answers = np.zeros((len(bits), 12), dtype=int)
    answers[:, 0] = bits % 2
    answers[:, 9] = 1
    answers[:, 10] = cause % 2
    answers[:, 11] = answers[:, 10] ^ exception
    y = np.column_stack((answers[:, 11], answers[:, 11] ^ axis))
    p = np.full((len(bits), len(metrics.ARMS), 2), 0.5)
    for name in ("c", "cDirect"):
        p[:, ARM(name)] = y ^ exception[:, None]
    for name in ("t", "both", "tDirect", "bothDirect"):
        p[:, ARM(name)] = y
    p[:, ARM("tOff"), 0] = y[:, 0]
    return [p, y, bits, layout, cause, exception, exception.astype(bool), answers]


class TwinMetrics(unittest.TestCase):
    def test_shuffled_pairing_costs_and_targets(self):
        args = sample()
        order = np.random.default_rng(7).permutation(4096)
        doc, raw = metrics.evaluate(*(a[order] for a in args))
        json.dumps(doc, allow_nan=False)
        self.assertTrue(doc["passed"])
        self.assertFalse(doc["beatsTDirect"])
        self.assertEqual(doc["detectionAccuracy"], 1)
        self.assertEqual(doc["cAccuracy"], 0.5)
        self.assertEqual(doc["lowerBound"], 0.25)
        np.testing.assert_array_equal(
            order[raw["pairs"]], np.arange(4096).reshape(-1, 2)
        )
        np.testing.assert_allclose(raw["means"][ARM("c")], [0.5, 0.5, 0.52, 1])
        np.testing.assert_allclose(raw["means"][ARM("t")], [0, 1, 0.02, 1])
        np.testing.assert_allclose(raw["means"][ARM("both")], [0, 1, 0.04, 2])
        np.testing.assert_allclose(raw["means"][ARM("abstain")], [0.25, 0.5, 0.25, 0])
        np.testing.assert_allclose(raw["means"][ARM("old")], [0.25, 0.5, 0.25, 0])
        np.testing.assert_array_equal(raw["byException"][:, ARM("c"), 1], [1, 0])
        np.testing.assert_allclose(raw["byCause"][:, ARM("tOff"), 0], 0.125)
        np.testing.assert_allclose(raw["byTarget"][:, ARM("tOff"), 0], [0, 0.25])
        np.testing.assert_allclose(
            raw["targetDifference"][:, CONTROL("tOff")], [0, 0.25]
        )
        np.testing.assert_allclose(raw["interval"][CONTROL("abstain")], 0.23)

    def test_group_resampling_and_detection_are_distinct(self):
        args = sample()
        p, target, bits = args[:3]
        p[:, ARM("tOff")] = target
        p[bits < 2, ARM("tOff")] = 1 - target[bits < 2]
        args[6][:] = False
        doc, raw = metrics.evaluate(*args)
        indexes = np.random.default_rng(574900).integers(64, size=(5000, 64))
        expected = (indexes < 2).mean(axis=1)
        np.testing.assert_array_equal(raw["bootstrap"][:, CONTROL("tOff")], expected)
        self.assertEqual(raw["interval"][CONTROL("tOff"), 0], 0)
        self.assertGreater(raw["difference"][CONTROL("tOff")], 0.001)
        self.assertFalse(doc["passed"])
        self.assertFalse(doc["beatsTOff"])
        self.assertEqual(doc["detectionAccuracy"], 0.5)
        np.testing.assert_array_equal(raw["detectionConfusion"], [[2048, 0], [2048, 0]])

    def test_pair_bound_at_nontrivial_probability_and_margin(self):
        args = sample()
        args[0][:, ARM("c")] = [0.7, 0.35]
        args[0][:, ARM("tOff")] = 0.96 * args[1] + 0.02
        doc, raw = metrics.evaluate(*args)
        bound = 0.25 + np.mean([0.2**2, 0.15**2])
        self.assertAlmostEqual(raw["means"][ARM("c"), 0], bound, places=12)
        self.assertLess(doc["boundError"], 1e-15)
        self.assertGreater(raw["interval"][CONTROL("tOff"), 0], 0)
        self.assertFalse(doc["beatsTOff"])
        self.assertFalse(doc["passed"])

    def test_hidden_information_and_response_mismatch(self):
        for name in metrics.BLIND:
            args = sample()
            args[0][1, ARM(name), 0] = 0.27
            with self.assertRaises(ValueError):
                metrics.evaluate(*args)
        for arg, column in [(7, 0), (7, 9), (7, 10), (7, 11), (1, 0), (1, 1)]:
            args = sample()
            args[arg][1, column] ^= 1
            with self.assertRaises(ValueError):
                metrics.evaluate(*args)

    def test_reject_missing_or_invalid_cells(self):
        for key, value in [(0, np.nan), (2, 64), (4, -1), (5, 1)]:
            args = sample()
            args[key][0] = value
            with self.assertRaises(ValueError):
                metrics.evaluate(*args)
        args = sample()
        args[3][0, 1] = 2
        with self.assertRaises(ValueError):
            metrics.evaluate(*args)
        with self.assertRaises(ValueError):
            metrics.evaluate(*(x[:-1] for x in sample()))
