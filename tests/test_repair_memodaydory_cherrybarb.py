import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_cherrybarb as c


class CherrybarbTest(unittest.TestCase):
    def test_marginalization(self):
        model = c.r.Model(c.MIX, Q(2, 3), Q(1, 2), Q(2, 5), Q(1, 9))
        mixed = c.initial(model)
        single, common = (c.initial(model._replace(kind=k)) for k in c.r.KINDS)
        for i, w in enumerate(mixed):
            self.assertEqual(
                Q(w, sum(mixed)),
                (Q(single[i], sum(single)) + Q(common[i], sum(common))) / 2,
            )
        self.assertEqual(c.common_probability(mixed), Q(1, 2))
        independent = c.initial(model._replace(kind=c.INDEPENDENT))
        self.assertEqual(
            independent[0] * independent[3], independent[1] * independent[2]
        )
        self.assertNotEqual(independent, mixed)

    def test_given_device_signs(self):
        for i, prob in enumerate((Q(3, 5), Q(0), Q(0), Q(1))):
            state = [0] * 8
            state[4 + i] = 3
            self.assertEqual(c.common_probability(state), prob)

    def test_unequal_paths(self):
        row = c.evidence_row()
        c.accumulate(row, Q(2, 7), Q(3, 7), (1, 0, 0, 0, 0, 0, 0, 0), (1, 2))
        self.assertEqual(row["tv"], Q(1, 14))
        self.assertEqual(row["both_devices_mass"], Q(5, 14))
        self.assertEqual(row["mean_common_given_common"], Q(9, 35))
        self.assertEqual(row["unchanged_mass"], 0)

    def test_information_conditions(self):
        self.assertFalse(c.identifiable((0, 1, 0, 2, 0), Q(1, 2)))
        self.assertTrue(c.identifiable((0, 1, 0, 0, 1), Q(1, 2)))
        self.assertFalse(c.identifiable((0, 2, 0, 0, 1), Q(0)))
        self.assertTrue(c.identifiable((1, 0, 0, 2, 0), Q(0)))
