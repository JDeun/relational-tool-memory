import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_copies_metrics as metrics


def synthetic():
    code, s, axis, a, b, c = np.array(list(np.ndindex(64, 4, 2, 2, 2, 2))).T
    base = (code[:, None] >> ((s[:, None] + np.arange(4)) % 4)) & 1
    old = (code >> (4 + axis)) & 1
    other = (code >> (5 - axis)) & 1
    fresh = np.column_stack((a, b, c))
    answers = np.column_stack(
        (
            base,
            base[:, :3] ^ old[:, None],
            base[:, :2] ^ other[:, None],
            base[:, :3] ^ fresh,
        )
    )
    offset = np.column_stack((base[:, 3], base[:, 3] ^ other))
    target = np.stack((offset, 1 - offset), axis=1)
    # Independent likelihood-ratio reconstruction using the four reliabilities.
    logit = (2 * old - 1) * np.log(3) + (2 * fresh.sum(axis=1) - 3) * np.log(4)
    q = 1 / (1 + np.exp(-logit))
    optimal = np.where(offset == 0, q[:, None], 1 - q[:, None])
    p = np.full((4096, 3, 6, 2), 0.5)
    p[:, :, 0] = optimal[:, None]
    p[:, :, 5] = 1 - optimal[:, None]
    shift = np.max(np.abs(p[:, 1, 5] - p[:, 1, 0]), axis=1)
    return [p, target, np.column_stack((s, axis)), answers, np.zeros(4096), shift]


class CopiesMetrics(unittest.TestCase):
    def test_shuffled_weighted_oracle_and_ties(self):
        inputs = synthetic()
        order = np.random.default_rng(16).permutation(4096)
        doc, raw = metrics.evaluate(*(x[order] for x in inputs))
        json.dumps(doc, allow_nan=False)
        self.assertTrue(doc["passPrimary"])
        self.assertTrue(doc["passSecondary"])
        self.assertEqual(doc["checks"][3], 0)
        self.assertEqual(raw["means"].shape, (3, 7, 3))
        self.assertEqual(raw["byTarget"].shape, (2, 3, 7, 3))
        np.testing.assert_array_equal(raw["policies"], order // 64)
        np.testing.assert_allclose(
            raw["direct"], inputs[0][order, 0, 0], atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            raw["byTarget"][:, :, -1, 0], 83568 / 1176721, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(
            raw["byTarget"][:, :, -1, 1], 0.896, atol=1e-14, rtol=0
        )
        np.testing.assert_allclose(raw["byTarget"][:, :, 1, 0], 0.25)
        np.testing.assert_allclose(raw["byTarget"][:, :, 1, 1], 0.5)
        np.testing.assert_allclose(raw["interval"], 0.25 - doc["floor"])
        np.testing.assert_allclose(raw["weights"].sum(), 512)

    def test_policy_resampling_and_one_affected_goal(self):
        inputs = synthetic()
        p = inputs[0]
        p[:, 1, 1] = p[:, 1, 0]
        p[:128, 1, 1, 1] = 0.5
        doc, raw = metrics.evaluate(*inputs)
        draws = np.random.default_rng(575200).integers(64, size=(5000, 64))
        expected = (draws < 2).mean(axis=1) * (0.25 - doc["floor"]) / 2
        np.testing.assert_allclose(raw["bootstrap"][:, 0], expected, atol=1e-14, rtol=0)
        self.assertEqual(raw["interval"][0, 0], 0)
        self.assertGreater(raw["difference"][0], 0.001)
        self.assertTrue(doc["passed"])
        self.assertFalse(doc["passSecondary"])
        self.assertGreater(raw["byTarget"][1, 1, 1, 0], raw["byTarget"][0, 1, 1, 0])

    def test_primary_independent_of_secondary(self):
        for case in ("copies", "restoration", "unchanged"):
            inputs = synthetic()
            if case == "copies":
                inputs[0][0, 0, 0, 0] = 0.5
            elif case == "restoration":
                inputs[4][0] = np.nextafter(1e-10, 1)
            else:
                inputs[0][:, 1, 5] = inputs[0][:, 1, 0]
                inputs[5][:] = 0
            doc, _ = metrics.evaluate(*inputs)
            self.assertFalse(doc["passed"])
            self.assertTrue(doc["passSecondary"])

    def test_invalid_factorial_data_or_audit(self):
        for k, index in [(3, (0, 11)), (3, (0, 5)), (1, (0, 0, 1))]:
            inputs = synthetic()
            inputs[k][index] ^= 1
            with self.assertRaises((AssertionError, ValueError)):
                metrics.evaluate(*inputs)
        inputs = synthetic()
        inputs[5][0] = 0
        with self.assertRaises(AssertionError):
            metrics.evaluate(*inputs)
        with self.assertRaises(ValueError):
            metrics.evaluate(*(x[:-1] for x in synthetic()))
