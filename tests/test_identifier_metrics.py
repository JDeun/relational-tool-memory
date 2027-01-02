"""Synthetic checks for branch weighting, disclosure and paired tool statistics."""

import itertools
import math
import statistics
import unittest

import numpy as np
import rtm_identifier_metrics as m


def _replies(mask):
    return np.where(
        mask[:, :, None, :], np.array([0, 1])[None, None, :, None], 2
    ).astype(np.uint8)


class IdentifierMetrics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(704)
        self.p = rng.integers(17, size=(5, 2, 48)) / 16
        self.mask = rng.random(self.p.shape) < 0.125
        self.reply = _replies(self.mask)
        self.truth = rng.integers(2, size=(2, 2, 48), dtype=np.uint8)

    def test_joint_enumeration_and_paired_tools(self):
        q, price = 0.375, 1 / 32
        result = m.metrics(self.p, self.mask, self.reply, self.truth, q, price)
        pre = np.empty_like(self.p)
        revised = np.empty(self.reply.shape)
        cost = np.empty_like(revised)
        before = np.zeros(len(self.p))
        blocks = np.zeros((len(self.p), 12))
        for method, direction, flip, item in np.ndindex(self.reply.shape):
            i = (method, direction, item)
            j = (method, direction, flip, item)
            original = self.p[i]
            pre[i] = (1 - q) * original + q * (1 - original)
            revised[j] = 1 - original if flip else original
            if not self.mask[i]:
                revised[j] = pre[i]
            target = int(self.truth[direction, flip, item])
            cost[j] = (revised[j] - target) ** 2 + (price if self.mask[i] else 0)
            weight = (q if flip else 1 - q) / 2
            before[method] += weight * (pre[i] - target) ** 2 / 48
            blocks[method, item // 4] += weight * cost[j] / 4
        for key, expected in (
            ("pre", pre),
            ("updated", revised),
            ("cost", cost),
            ("before", before),
            ("tool", blocks),
            ("post", blocks.mean(axis=1)),
        ):
            self.assertEqual(result[key].shape, expected.shape)
            np.testing.assert_allclose(result[key], expected, atol=1e-14, rtol=0)

        for i, diff in enumerate(blocks - blocks[0]):
            delta = math.fsum(diff) / 12
            se = statistics.stdev(diff) / math.sqrt(12)
            signs = itertools.product((-1, 1), repeat=12)
            exceed = sum(math.fsum(diff * s) >= math.fsum(diff) for s in signs)
            self.assertAlmostEqual(result["delta"][i], delta)
            self.assertAlmostEqual(result["se"][i], se)
            self.assertEqual(result["sign"][i], exceed / 4096)
            self.assertEqual(result["passes"][i], delta >= 0.005 and delta > 2 * se)

    def test_paid_answer_corrects_mapping_only(self):
        p = np.full((1, 2, 48), 0.8)
        mask = np.zeros_like(p, dtype=bool)
        mask[0, 1, 3] = True
        truth = np.zeros((2, 2, 48), dtype=int)
        result = m.metrics(p, mask, _replies(mask), truth)
        np.testing.assert_allclose(result["pre"], 0.65)
        np.testing.assert_allclose(result["updated"][0, 1, :, 3], [0.8, 0.2])
        np.testing.assert_allclose(result["cost"][0, 1, :, 3], [0.68, 0.08])
        np.testing.assert_allclose(result["cost"][0, 0], 0.65**2)
        self.assertAlmostEqual(
            result["post"][0], (95 * 0.65**2 + 0.75 * 0.68 + 0.25 * 0.08) / 96
        )

    def test_probability_endpoints_and_excluded_branches(self):
        for flip in (0, 1):
            result = m.metrics(
                self.p, self.mask, self.reply, self.truth, q=flip, price=0
            )
            p = self.p if flip == 0 else 1 - self.p
            expected = ((p - self.truth[:, flip]) ** 2).mean(axis=(1, 2))
            np.testing.assert_allclose(result["before"], expected)
            np.testing.assert_allclose(result["post"], expected)
            np.testing.assert_array_equal(result["updated"][:, :, flip], p)

    def test_override_preserves_blind_predictions_and_other_arms(self):
        mask = self.mask.copy()
        mask[1] = False
        p = self.p.copy()
        p[1, 1] = p[1, 0]
        args = (p, mask, _replies(mask), self.truth)
        regular = m.metrics(*args)
        pre = regular["pre"].copy()
        pre[1] = p[1]
        actual = m.metrics(*args, pre_override=pre)
        np.testing.assert_array_equal(actual["pre"], pre)
        for flip in (0, 1):
            np.testing.assert_array_equal(actual["updated"][1, :, flip], p[1])
        self.assertAlmostEqual(actual["before"][1], actual["post"][1])
        for key in ("before", "post", "cost", "updated"):
            np.testing.assert_array_equal(actual[key][2:], regular[key][2:])
        for bad in (pre[0], pre[:, :1], pre + 1, pre * np.nan):
            with self.assertRaises(ValueError):
                m.metrics(*args, pre_override=bad)

    def test_sign_ties_and_uncertainty_gate(self):
        p = np.zeros_like(self.p)
        p[1] = 0.125
        p[2] = 0.0625
        p[3, :, :4] = 0.5
        p[4, :, :4] = 0.5
        p[4, :, 4:8] = 0.0
        p[0, :, 4:8] = 0.5
        p[1:4, :, 4:8] = np.sqrt(0.25 + p[1:4, :, 4:8] ** 2)
        mask = np.zeros_like(p, dtype=bool)
        result = m.metrics(p, mask, _replies(mask), self.truth * 0, q=0)
        np.testing.assert_array_equal(
            result["passes"], [False, True, False, False, False]
        )
        np.testing.assert_array_equal(
            result["sign"], [1, 1 / 4096, 1 / 4096, 0.5, 0.75]
        )

    def test_reject_bad_axes_and_values(self):
        p, mask, reply, y = self.p, self.mask, self.reply, self.truth
        for args in (
            (p[:0], mask[:0], reply[:0], y),
            (p[0], mask, reply, y),
            (p[:, :1], mask, reply, y),
            (p[:, :, :47], mask, reply, y),
            (p, mask[1:], reply, y),
            (p, mask.astype(int), reply, y),
            (p, mask, reply[:, :, 0], y),
            (p, mask, reply, y[:, :1]),
            (p + 1, mask, reply, y),
            (p * np.nan, mask, reply, y),
            (p, mask, reply, y * 2),
            (p, mask, reply, y, -0.1),
            (p, mask, reply, y, 1.1),
            (p, mask, reply, y, 0.4, -0.1),
            (p, mask, reply, y, 0.4, np.inf),
        ):
            with self.assertRaises(ValueError):
                m.metrics(*args)

    def test_reject_misreported_or_unpaid_answers(self):
        for selected, flip, value in (
            (False, 0, 0),
            (False, 1, 1),
            (True, 0, 1),
            (True, 0, 2),
            (True, 1, 3),
        ):
            bad = self.reply.copy()
            method, direction, item = np.argwhere(self.mask == selected)[0]
            bad[method, direction, flip, item] = value
            with self.assertRaises(ValueError):
                m.metrics(self.p, self.mask, bad, self.truth)
