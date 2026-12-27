import unittest
from itertools import product
from math import prod

import rtm_repair_memodaydory_grayling as m


class Verification(unittest.TestCase):
    def test_identical_targets_leave_swap_prior_unchanged(self):
        case = m.condition(m.belief((1, 1, -1, -1, 1, 1), 2), (-1, 1))
        self.assertEqual(case.swapped, (sum(case.initial) // 4,) * 3)
        choices = m.policies(case)
        self.assertEqual(choices["gain_gated"][0], m.STOP)
        for j in range(3):
            self.assertEqual(m.outcome(case, j).hit, max(case.initial))
            self.assertEqual(choices[f"fixed{j}_gated"][0], m.STOP)

    def test_single_mixed_history(self):
        history = (-1, 1, -1, -1, 1, -1)
        query = (1, -1)
        atoms = []
        for (sensor, polarity), mask in product(m.ROLES, product((0, 1), repeat=3)):
            clean = [polarity * x[sensor] for group in m.GROUPS for x in group]
            order = [2 * j + (i ^ mask[j]) for j in range(3) for i in (0, 1)]
            count = sum(history[i] == clean[k] for i, k in enumerate(order))
            mass = 7**count * prod(1 if bit else 7 for bit in mask)
            atoms.append((sensor, polarity, mask, mass))
        case = m.condition(m.belief(history, 1), query)
        self.assertEqual(case, m.independent_case(atoms, query))
        for branch in case.reports:
            self.assertEqual(tuple(map(sum, zip(*branch, strict=True))), case.initial)

    def test_cost_tie_stops(self):
        # Abstract branch weights with a one-in-128 expected gain.
        case = m.Case((64, 64), (((33, 32), (31, 32)),) * 3, (72, 64, 24))
        choices = m.policies(case)
        self.assertEqual(choices["gain_always"][0], 0)
        self.assertEqual(choices["gain_gated"][0], -1)
        self.assertEqual(choices["likely_always"][0], 0)
        self.assertEqual(choices["uncertain_always"][0], 1)
        self.assertEqual(choices["gain_always"][1].net(), choices["stop"][1].net())
        self.assertEqual(m.predict(case.initial), 1)

    def test_repair_and_loss(self):
        case = m.Case(
            (64, 64),
            (((32, 32), (32, 32)), ((50, 14), (14, 50)), ((32, 32), (32, 32))),
            (100, 17, 63),
        )
        choices = m.policies(case)
        self.assertEqual(choices["gain_gated"], (1, m.Outcome(100, 128, 50, 14, 17)))
        self.assertEqual(choices["likely_always"][0], 0)
        self.assertEqual(choices["uncertain_always"][0], 2)
        self.assertEqual(choices["likely_gated"][0], m.STOP)
        self.assertEqual(choices["uncertain_gated"][0], m.STOP)

    def test_exact_summary(self):
        sample = m.Outcome(m.DEN // 4, m.DEN // 2, m.DEN // 8, m.DEN // 16, m.DEN // 4)
        total = m.combined([sample, sample])
        row = m.record(total, [0, m.DEN, 0])
        self.assertEqual(row["net"], "63/128")
        self.assertEqual(row["swapped_if_paid"], "1/2")
        self.assertEqual(row["changed"], "3/8")
        self.assertEqual(row["by_index"], ["0", "1", "0"])

    def test_no_swap(self):
        case = m.condition(m.belief((1, -1, -1, 1, 1, 1), 0), (1, 1))
        self.assertEqual(case.swapped, (0, 0, 0))
        self.assertEqual(m.policies(case)["gain_gated"][0], -1)
        with self.assertRaises(ValueError):
            m.outcome(case, 3)
