"""Synthetic counterfactual checks for two noncomplementary role predictions."""

import unittest

import numpy as np
import rtm_concordance_policy as policy
import rtm_priority_observe as observe


def fixtures(p):
    observed = np.broadcast_to(
        np.array([[0, 1], [1, 0]], dtype=np.uint8)[:, :, None], (2, 2, 2, 12)
    ).copy()
    obs = observe.model(observed)
    plan = policy.prepare(p, obs)
    replies = np.stack(
        [np.broadcast_to(np.arange(2)[:, None], observed.shape), observed]
    )
    replies = np.where(plan["request"][:, None, None, None], replies, 2)
    y = np.tile([1, 1, 0, 0], 12)
    truth = np.array([[y, 1 - y], [1 - y, y]], dtype=np.uint8)
    return plan, obs, {"truth": truth, "probe": replies}


def explicit(p, mask, obs, truth):
    """Sum each local hidden world over every compatible global alert vector."""
    tool = np.zeros((4, 12))
    weight = obs["weight"]
    for t in range(12):
        bit = obs["grid"][:, t]
        q = np.where(bit[:, None], 0.5, 0.1)
        values = p[:, 4 * t : 4 * t + 4]
        prior = (1 - q) * values[0] + q * values[1]
        for rule in range(4):
            buy = mask[rule, :, t]
            for order, flip in np.ndindex(2, 2):
                local = (0.25 if order else 0.75) * (0.25 if flip else 0.75)
                given = local / (0.375 if order ^ flip else 0.625)
                compatible = bit == (order ^ flip)
                target = truth[0, flip, 4 * t : 4 * t + 4]
                updated = prior.copy()
                if rule in (0, 1):
                    updated[buy] = values[flip]
                loss = ((updated - target) ** 2).mean(axis=1) + 0.04 / 4 * buy
                tool[rule, t] += np.sum(weight[compatible] * given * loss[compatible])
    return tool


class ConcordancePolicyTest(unittest.TestCase):
    def test_noncomplementary_full_enumeration(self):
        p = np.random.default_rng(5922).uniform(size=(2, 4, 2, 48))
        v, obs, events = fixtures(p)
        result = policy.evaluate(v, obs, events)
        self.assertEqual(v["mask"].shape, (2, 4, 4, 4096, 12))
        self.assertLessEqual(v["mask"].sum(-1).max(), 3)
        self.assertFalse(v["mask"][:, :, 3].any())
        np.testing.assert_array_equal(v["mask"][:, :, 2], v["mask"][:, :, 0])
        self.assertGreater(result["restoreChecks"], 0)
        for model, arm in np.ndindex(2, 4):
            mask = v["mask"][model, arm]
            np.testing.assert_array_equal(mask[1], v["mask"][model, 1, 0])
            if arm <= 1:
                expected = explicit(p[model, arm], mask, obs, events["truth"])
                np.testing.assert_allclose(
                    result["tool"][model, arm], expected, rtol=0, atol=1e-12
                )
            count = mask.sum(-1) @ obs["weight"]
            np.testing.assert_allclose(result["count"][model, arm], count, atol=1e-12)
        delta = result["tool"] - result["tool"][:, :1]
        se = delta.std(-1, ddof=1) / np.sqrt(12)
        np.testing.assert_allclose(result["delta"], delta.mean(-1))
        np.testing.assert_allclose(result["se"], se)
        np.testing.assert_array_equal(
            result["passes"], (delta.mean(-1) >= 0.005) & (delta.mean(-1) > 2 * se)
        )

    def test_identical_roles_do_not_benefit_from_other_arm_checks(self):
        p = np.full((2, 3, 2, 48), 0.95)
        p[:, 1, 0] = np.tile([1, 1, 0, 0], 12)
        p[:, 1, 1] = 1 - p[:, 1, 0]
        v, obs, events = fixtures(p)
        result = policy.evaluate(v, obs, events)
        np.testing.assert_array_equal(result["count"][:, 0, [0, 2, 3]], 0)
        np.testing.assert_allclose(result["count"][:, :, 1], 3)
        np.testing.assert_allclose(result["cost"][:, 0, 0], result["cost"][:, 0, 3])
        np.testing.assert_allclose(
            result["cost"][:, 0, 1] - result["cost"][:, 0, 0], 3 * 0.04 / 48
        )
        np.testing.assert_allclose(result["cost"][:, 1, 3], 0.625 * 0.09 + 0.375 * 0.25)
        np.testing.assert_allclose(
            result["cost"][:, 1, 2] - result["cost"][:, 1, 3], 3 * 0.04 / 48
        )
        np.testing.assert_array_equal(np.flatnonzero(v["mask"][0, 1, 0, 0]), [0, 1, 2])

    def test_union_cannot_supply_unpurchased_information(self):
        p = np.zeros((2, 2, 2, 48))
        p[:, 0, 1, :4] = 1
        p[:, 1, 1, 4:8] = 1
        v, obs, events = fixtures(p)
        np.testing.assert_array_equal(v["request"][:, :2], True)
        np.testing.assert_array_equal(v["request"][:, 2:], False)
        result = policy.evaluate(v, obs, events)
        np.testing.assert_array_equal(
            result["tool"][:, 0, 0, 1:], result["tool"][:, 0, 3, 1:]
        )
        for probe_id, tool, bad in ((0, 0, 2), (1, 0, 1), (0, 3, 0)):
            corrupt = events["probe"].copy()
            corrupt[probe_id, :, 0, 0, tool] = bad
            with self.assertRaises(ValueError):
                policy.evaluate(v, obs, {**events, "probe": corrupt})

    def test_empty_requests_and_invalid_predictions(self):
        p = np.full((2, 2, 2, 48), 0.5)
        v, obs, events = fixtures(p)
        self.assertFalse(v["request"].any())
        out = policy.evaluate(v, obs, events)
        np.testing.assert_allclose(out["cost"], 0.25)
        self.assertFalse(out["passes"].any())
        for bad in (p[:, :1], p[..., :-1], np.full_like(p, np.nan)):
            with self.assertRaises(ValueError):
                policy.prepare(bad, obs)
        v["mask"][0, 0, 0, 0, 1] = True
        with self.assertRaises(ValueError):
            policy.evaluate(v, obs, events)
