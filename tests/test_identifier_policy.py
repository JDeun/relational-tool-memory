"""Synthetic checks of mapping uncertainty, purchase limits and reply isolation."""

import unittest

import numpy as np
import rtm_identifier_policy as policy


class IdentifierPolicy(unittest.TestCase):
    def test_prior_and_expected_brier_by_world(self):
        p = np.linspace(0, 1, 48)
        for q in (0.0, 0.12, 0.25, 0.5, 0.85, 1.0):
            a = policy.plan(p, q)
            prior = np.zeros_like(p)
            risk = np.zeros_like(p)
            verified = np.zeros_like(p)
            for flip, weight in enumerate((1 - q, q)):
                observed = 1 - p if flip else p
                for outcome, chance in enumerate((1 - p, p)):
                    truth = outcome ^ flip
                    prior += weight * chance * truth
                    risk += weight * chance * (a["pre"] - truth) ** 2
                    verified += weight * chance * (observed - truth) ** 2
            np.testing.assert_allclose(a["pre"], prior, atol=1e-15, rtol=0)
            np.testing.assert_allclose(a["gain"], risk - verified, atol=1e-15, rtol=0)
            np.testing.assert_allclose(verified, p * (1 - p), atol=1e-15, rtol=0)
            if q in (0.0, 1.0):
                self.assertFalse(a["mask"].any())

    def test_priority_orientation_and_independent_rows(self):
        p = np.linspace(0, 1, 2 * 3 * 48).reshape(2, 3, 48)
        p[0, 1] = 0.5
        p[1, 2] = 0.9
        a, b = policy.plan(p), policy.plan(1 - p)
        np.testing.assert_allclose(a["pre"] + b["pre"], 1.0, rtol=0, atol=1e-15)
        for key in ("gain", "order", "mask"):
            np.testing.assert_array_equal(a[key], b[key])
        tie = np.random.default_rng(585301).permutation(48)
        for i, j in np.ndindex(2, 3):
            score = np.round(0.1875 * (2 * p[i, j] - 1) ** 2, 14)
            priority = sorted(range(48), key=lambda k: (-score[k], tie[k]))
            expected = [k for k in priority if score[k] > 0.04][:12]
            np.testing.assert_array_equal(a["order"][i, j], priority)
            np.testing.assert_array_equal(
                np.flatnonzero(a["mask"][i, j]), sorted(expected)
            )
            separate = policy.plan(p[i, j])
            for key in a:
                np.testing.assert_array_equal(a[key][i, j], separate[key])

    def test_threshold_is_strict_after_rounding(self):
        p = np.full(48, 0.5)
        targets = np.array([0.04, 0.04 + 2e-15, 0.04 + 8e-15, 0.04 - 8e-15])
        p[:4] = 0.5 + 0.5 * np.sqrt(targets / 0.1875)
        np.testing.assert_array_equal(np.flatnonzero(policy.plan(p)["mask"]), [2])
        for cap in (0, 1, 4, 12, 48):
            r = policy.plan(np.zeros(48), cap=cap)
            self.assertEqual(r["mask"].sum(), cap)
            np.testing.assert_array_equal(
                r["mask"], np.random.default_rng(585301).permutation(48) < cap
            )
        self.assertFalse(policy.plan(np.ones(48), price=0.1875)["mask"].any())
        self.assertFalse(policy.plan(np.full(48, 0.5), price=0)["mask"].any())

    def test_only_purchased_mapping_can_change_prediction(self):
        p = np.linspace(0.0, 1.0, 48)
        a = policy.plan(p)
        mask, pre = a["mask"], a["pre"]
        reply = np.where(mask, 0, 2)
        baseline = policy.update(p, pre, mask, reply)
        np.testing.assert_array_equal(baseline, np.where(mask, p, pre))
        i = np.flatnonzero(mask)[2]
        reply[i] = 1
        altered = policy.update(p, pre, mask, reply)
        self.assertEqual(altered[i], 1 - p[i])
        np.testing.assert_array_equal(np.flatnonzero(altered != baseline), [i])
        reply[i] = 0
        np.testing.assert_array_equal(policy.update(p, pre, mask, reply), baseline)
        for row, bit in (
            (i, 2),
            (i, -1),
            (i, 3),
            (i, 0.3),
            (i, np.nan),
            (np.flatnonzero(~mask)[1], 1),
        ):
            bad = reply.astype(float)
            bad[row] = bit
            with self.assertRaises(ValueError):
                policy.update(p, pre, mask, bad)
        for values in (
            (p, pre, mask.astype(int), reply),
            (p, pre, mask, reply[None]),
            (p, pre[None], mask, reply),
        ):
            with self.assertRaises(ValueError):
                policy.update(*values)

    def test_controls_and_invalid_probabilities(self):
        p = np.linspace(0, 1, 48)
        for invalid in (p[:-1], p + 1, p - 1, p * np.nan, p[0]):
            with self.assertRaises(ValueError):
                policy.plan(invalid)
        for kwargs in (
            {"q": -1},
            {"q": 1.1},
            {"q": np.nan},
            {"q": p},
            {"price": -1},
            {"price": np.inf},
            {"cap": True},
            {"cap": -1},
            {"cap": 1.2},
            {"cap": 49},
        ):
            with self.assertRaises(ValueError):
                policy.plan(p, **kwargs)
