"""Decision tables must be independent of the upcoming observations."""

import unittest

import numpy as np
from rtm_repair_memodayplanlookup_audit import check_plan
from rtm_repair_memodayplanlookup_data import read
from rtm_repair_memodayplanlookup_plan import build, choose
from rtm_repair_memodayprobeagain_measure import rank


class QueryPlan(unittest.TestCase):
    def test_unobserved_and_equal_direction_cases(self):
        rng = np.random.default_rng(112)
        bank = {
            "totals": np.zeros((1, 2, 32), np.int64),
            "tie": np.arange(32)[None],
            "episodes": rng.choice([-1, 1], size=(1, 32, 32)),
        }
        result = build(bank)
        order, old, now = rank(bank["totals"][0], bank["tie"][0])
        check_plan(
            old,
            now,
            order,
            np.stack([np.arange(32) < 16, result["group"][0]]),
            result["total"][0],
        )
        with self.assertRaises(AssertionError):
            perturbed = result["total"][0].copy()
            perturbed[127, 7, 1, 31] += 1
            check_plan(
                old,
                now,
                order,
                np.stack([np.arange(32) < 16, result["group"][0]]),
                perturbed,
            )

    def test_ties(self):
        t = np.zeros((3, 8, 2, 32), np.int64)
        t[1:, 2:4, 1, 0] = -3
        t[2, 7, 0, 5] = 3
        np.testing.assert_array_equal(choose(t), [7, 2, 7])

    def test_saved(self):
        self.assertTrue(read(9415)["reproduced"])
        self.assertTrue(read(9414)["restored"])
