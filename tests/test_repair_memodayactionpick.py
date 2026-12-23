"""Synthetic tests for the sensitivity-weighted ninth observation in R9256–59."""

import unittest
from unittest.mock import Mock

import numpy as np
from rtm_repair_memodayactionpick_data import sensitivity
from rtm_repair_memodayactionpick_measure import Queries, choose, compile_policy
from rtm_repair_memodayactionpick_score import aggregate, assess, contrast, count

eq = np.testing.assert_array_equal


def choices():
    ranks = np.tile(np.arange(8), (256, 1))
    gain = np.zeros((256, 32, 32))
    demand = np.ones(32, int)
    demand[16:20] = 9
    return {"ranks": ranks}, gain, demand


class ActionPickTest(unittest.TestCase):
    def test_sensitivity_counts_both_languages_and_institutions_per_rule(self):
        pred = np.zeros((6, 2, 64, 4), np.int8)
        pred[0, 0, :2] = 1
        pred[1, 0, 1, 0] = 1
        pred[1, 1, 2, :2] = 1
        pred[2, :, 3] = 1
        pred[-1, 1, -1, -1] = 1
        expected = np.zeros((6, 32), int)
        expected[0, 0] = 16
        expected[1, :2] = [2, 4]
        expected[-1, -1] = 2
        eq(sensitivity(pred), expected)
        for bad in (pred[:-1], pred[:, :1], pred * 2, -pred):
            with self.assertRaises(ValueError):
                sensitivity(bad)

    def test_demand_fallback_and_sensitivity_weight_target_not_probe(self):
        table, gain, demand = choices()
        gain[:, 2, :] = 1  # The tempting probe at rank 2 was already used.
        gain[:, 10, 17] = 0.125
        gain[:, 12, 21] = 0.25
        limit = np.zeros(32, int)
        eq(choose(table, gain, demand, limit), np.full(256, 10))
        eq(choose(table, gain, demand, np.ones(32)), np.full(256, 10))
        limit[[17, 21]] = [2, 16]
        eq(choose(table, gain, demand, limit), np.full(256, 12))
        # If sensitivity alone mattered, rank 12 would still win here.
        limit[17] = 4
        eq(choose(table, gain, demand, limit), np.full(256, 10))

    def test_round_before_breaking_ties_and_exclude_each_leafs_seen_ranks(self):
        table, gain, demand = choices()
        gain[:, 8, 20] = 0.25
        gain[:, 9, 20] = 0.25 + 4e-13
        gain[1, 9, 20] += 2e-13
        table["ranks"][2, 0] = 8
        gain[3] = 0
        picked = choose(table, gain, demand, np.ones(32))
        eq(picked[:4], [8, 9, 9, 8])
        self.assertFalse((picked[:, None] == table["ranks"]).any())

    def test_invalid_weights_and_out_of_range_ninth_choices(self):
        table, gain, demand = choices()
        limit = np.ones(32)
        for bad_demand, bad_limit in (
            (demand[:-1], limit),
            (demand, limit[:, None]),
            (demand * 0, limit),
            (-demand, limit),
            (demand, -limit),
            (demand, limit * 17),
            (demand, limit * np.nan),
        ):
            with self.assertRaises(ValueError):
                choose(table, gain, bad_demand, bad_limit)
        table["posterior"] = np.zeros((256, 32))
        for bad in (-1, 32):
            choice = np.full((256, 4), 8)
            choice[-1, 0] = bad
            with self.assertRaisesRegex(ValueError, "Bad last rank"):
                compile_policy(table, {"choice": choice}, 1)

    def test_fresh_observation_budget_has_four_fixed_batches(self):
        db = Mock()
        queries = Queries(db)
        for start, end in ((0, 3), (3, 6), (6, 8), (8, 9)):
            sites = list(range(start, end))
            with self.assertRaises(ValueError):
                queries.observe(sites, fresh=False)
            with self.assertRaises(ValueError):
                queries.observe([*sites, end], fresh=True)
            queries.observe(sites, fresh=True)
            db.observe.assert_called_with(sites, fresh=True)
        with self.assertRaises(ValueError):
            queries.observe([9], fresh=True)
        self.assertEqual(db.observe.call_count, 4)

    def test_reader_specific_decisions_swap_only_conflicting_answers(self):
        target = np.zeros((2, 32, 8), int)
        target[1, :, :4] = 1
        pred = np.tile(target, (7, 1, 1, 1))
        pred[6, 1] = pred[6, 0]
        change = np.zeros((64, 4, 64, 32), bool)
        change[:, :, :32] = True
        early = change.copy()
        early[:, :, :16] = False
        decision = np.repeat(change[..., None, :], 7, axis=3)
        for arm in range(7):
            decision[:, :, :arm, arm] = False
        by = count(
            pred, target, {"change": change, "early": early, "decision": decision}
        )
        for reader in range(6):
            # Each wrong source loses eight of sixteen answers.
            eq(by[0, 0, 0, reader], [768, 896, 1024, 1024 - 8 * (reader + 1)])
        eq(by[..., 6, :], 768)

    def test_contrast_order_keeps_off_and_alone_distinct_from_direct(self):
        values = np.arange(28).reshape(7, 4)
        eq(contrast(values), [1] * 6 + [3, 2, -24, -4, -8, -12, -16, -20])

    def test_resampled_denominator_uses_demand_in_each_draw(self):
        weight = np.ones((64, 32), int)
        weight[:, :4] = 9
        by = np.zeros((64, 4, 32, 7, 4), np.int64)
        by[:16, :3, :4, 0, 3] = 1024
        by[:, 3, 4:, 0, 3] = 1024
        out = aggregate(by, weight)
        self.assertEqual(out["primary"][0, 3], 72)
        self.assertEqual(out["exceptions"][0, 3], 224)
        self.assertEqual(out["effect"][0], 72)
        rng = np.random.default_rng(925801)
        active = (rng.integers(64, size=(4096, 64)) < 16).sum(1)
        high = (rng.integers(32, size=(4096, 32)) < 4).sum(1)
        expected = 512 * (active / 64) * (9 * high / (32 + 8 * high))
        np.testing.assert_allclose(out["ci"][0], np.quantile(expected, [0.025, 0.975]))
        zero = weight.copy()
        zero[0, :2] = [0, 18]
        for bad in (weight[:-1], weight + 1, zero):
            with self.assertRaises(ValueError):
                aggregate(by, bad)

    def test_adoption_exact_ten_percent_and_performance_limits(self):
        summary, wall = boundaries()
        self.assertTrue(assess(summary, wall)["candidate"])
        wall[1, 1] += 1
        self.assertFalse(assess(summary, wall)["adopt"])
        for key, idx, value in (
            ("effect", 0, 0.999),
            ("ci", (0, 0), 0),
            ("exceptions", (0, 3), 198.999),
        ):
            summary, wall = boundaries()
            summary[key][idx] = value
            out = assess(summary, wall)
            self.assertFalse(out["adopt"])
            self.assertFalse(out["candidate"])

    def test_candidate_requires_off_and_each_direct_with_positive_low(self):
        for index in (8, 10, 11, 12, 13):
            for key in ("effect", "ci"):
                with self.subTest(index=index, key=key):
                    summary, wall = boundaries()
                    if key == "effect":
                        summary[key][index] -= 0.001
                    else:
                        summary[key][index, 0] = 0
                    out = assess(summary, wall)
                    self.assertTrue(out["adopt"])
                    self.assertFalse(out["candidate"])


def boundaries():
    effect = np.zeros(14)
    effect[0] = 1
    effect[8] = 24
    effect[10:] = 8
    exceptions = np.zeros((7, 4))
    exceptions[0, 2:] = [200, 199]
    ci = np.column_stack((effect / 2, effect * 2))
    # Total 550 ns versus 500 ns, with unequal baseline times per query.
    wall = np.ones((2, 7), np.int64)
    wall[:, :2] = [[300, 200], [200, 350]]
    return {"effect": effect, "ci": ci, "exceptions": exceptions}, wall
