"""Association-aware inspection with fresh and stale estimates of demand."""

import unittest

import numpy as np
import rtm_repair_memodaydemand_data as data
import rtm_repair_memodaydemand_policy as policy
import rtm_repair_memodaydemand_score as score

eq = np.testing.assert_array_equal


class DemandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = data.old.table.read(9128)
        cls.plan = data.old.read(9134)
        cls.gain = data.build(cls.table, cls.plan)["gain"]

    def test_uniform_load_recovers_symmetric_choice(self):
        decisions = policy._choices(self.table, self.gain, np.ones((2, 32)))
        for index in (0, 1, 3):
            eq(decisions[:, index], self.plan["choice"][:, 0])
        self.assertFalse(
            (decisions[:, :, None] == self.table["ranks"][:, None, :]).any()
        )

    def test_disjoint_site_weights(self):
        weights = policy._weights(3)
        eq(weights.sum(1), [64, 64])
        self.assertEqual(int((weights == 9).sum()), 8)
        self.assertFalse((weights > 1).all(0).any())
        current = policy._choices(self.table, self.gain, weights)
        swapped = policy._choices(self.table, self.gain, weights[::-1])
        eq(current[:, 1], swapped[:, 3])
        eq(current[:, 3], swapped[:, 1])
        self.assertTrue((current[:, 1] != current[:, 3]).any())

    def test_bad_plans(self):
        wrong = self.plan["after"].copy()
        wrong[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            data.build(self.table, self.plan | {"after": wrong})

    def test_demand_units(self):
        # Every base action is correct. A wrong sign at one popular site flips 16 actions,
        # and a weight of 9/2 increases that loss to 72 equivalent actions.
        bad = np.zeros((64, 4, 64, 5, 32), np.int8)
        bad[:, :, :, 1, 0] = 1
        bad[:, :, :, 3, 4] = 1
        w = np.ones((64, 2, 32), int)
        w[:, :, :4] = 9
        obs = {
            "decision": bad,
            "change": np.zeros((64, 4, 64, 32), np.int8),
            "weight": w,
        }
        sign = np.tile(np.array([1, -1])[None, :, None], (3, 1, 64))
        pred = np.tile((sign > 0)[:, None, :, :, None], (1, 9, 1, 1, 4))
        out = score.grade(obs, {"direction": sign, "pred": pred}, np.ones((64, 4), int))
        eq(out["errors"][0, 0, 0], [0, 4.5, 0, 0.5, 0])
        eq(out["hits"][0, 0, :, 0], [512, 440, 512, 504, 512])
        eq(out["point"], [4.5, 0.5, 72, -4.5])
        eq(out["passed"], [True, True, True, False])
