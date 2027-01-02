import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_korimako as k


class TestKorimako(unittest.TestCase):
    def test_information_sets(self):
        self.assertEqual(
            {key: len(cells) for key, cells in k.CELLS.items()},
            {
                "before": 1,
                "first": 4,
                "rates": 4,
                "agreement": 2,
                "agreement_rates": 8,
                "after": 16,
            },
        )
        for cell in k.CELLS["first"]:
            self.assertEqual(len({a for a, b in cell}), 1)
            self.assertEqual(len({b for a, b in cell}), 4)
        for x, y in k.CELLS["agreement_rates"]:
            self.assertEqual(x, (-y[0], -y[1]))

    def test_value_of_disagreement(self):
        hidden = ((True, False, Q(-3, 4), Q(1, 2)), (False, True, Q(3, 4), Q(1, 2)))
        hits = k.conditional_hits(hidden, Q(0))
        a, b = Q(3, 4), -Q(3, 4)
        self.assertEqual(hits["correction"][a, b], Q(25, 32))
        self.assertEqual(hits["correction"][-a, -b], Q(25, 32))
        self.assertEqual(hits["stop"][a, b], Q(1, 2))
        self.assertEqual(
            k.select(k.average_hits(hits, ((a, b), (-a, -b))), Q(1)), "correction"
        )
        self.assertEqual(
            k.select(k.average_hits(hits, ((a, a), (-a, -a))), Q(1)), "stop"
        )

    def test_tie_stops_without_unseen_sign(self):
        # Perfect knowledge of the second observation could change the action,
        # but this policy must make the same choice for all four completions.
        cell = k.CELLS["first"][0]
        hits = {action: {pair: Q(1, 2) for pair in cell} for action in k.COST}
        hits["correction"][cell[0]] += Q(1, 32)
        avg = k.average_hits(hits, cell)
        self.assertEqual(k.select(avg, Q(1)), "stop")
        self.assertEqual(k.select(avg, Q(1, 2)), "correction")
