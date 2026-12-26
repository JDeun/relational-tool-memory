"""Hand-computed small laws, with no model or device inputs."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_hawser as h


class HawserTests(unittest.TestCase):
    def test_direction_can_be_wrong_even_when_change_rate_is_known(self):
        high = h.law(F(7, 10), F(1, 4), F(9, 40))
        low = h.law(F(3, 10), F(1, 4), F(1, 40))
        self.assertEqual(high, tuple(F(x, 64) for x in (17, 15, 25, 7)))
        self.assertEqual(low, high[2:] + high[:2])
        for table, keep in ((high, True), (low, False)):
            self.assertEqual(sum(table[:2]), F(1, 2))
            self.assertEqual(h.choose(table), (True, keep, not keep))
            self.assertEqual(
                h.score(table, h.choose(table)),
                {"accuracy": F(5, 8), "calls": 1, "utility": F(121, 200)},
            )

    def test_no_information_and_one_paired_example(self):
        unknown = h.dependent(1, False)["optimal"]
        self.assertEqual(unknown, {"utility": F(1, 2), "accuracy": F(1, 2), "calls": 0})
        paired = h.dependent(1, True)["optimal"]
        self.assertEqual(paired["calls"], 1)
        self.assertEqual(paired["accuracy"], F(17, 32))
        self.assertEqual(paired["utility"], F(17, 32) - F(1, 50))
        self.assertEqual(h.horizon(1, paired["utility"] - unknown["utility"]), 2)

    def test_exact_indifference_saves_the_call(self):
        table = h.law(F(33, 50), F(1, 4))
        a = h.score(table, (False, True, True))
        b = h.score(table, (True, True, False))
        self.assertEqual(b["utility"], a["utility"])
        self.assertEqual(h.choose(table), (False, True, True))
        self.assertEqual(h.horizon(3, F(1, 100)), 7)
        self.assertIsNone(h.horizon(3, 0))

    def test_direct_observation_with_one_record(self):
        for d in (F(1, 8), F(1, 4)):
            answer = h.independent(1, d, F(7, 10))
            success = F(7, 10) - F(2, 5) * d
            best = success**2 + (1 - success) ** 2
            self.assertEqual(
                answer["optimal"], {"accuracy": best, "calls": 0, "utility": best}
            )
            self.assertEqual(answer["always"]["accuracy"], F(1, 2))
