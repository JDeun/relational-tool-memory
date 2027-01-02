import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_tripodfish as m


class SmallChecks(unittest.TestCase):
    def test_one_observation(self):
        model = m.Model(2)
        self.assertEqual(model.filtered((2,)), (1, 1, 6))
        self.assertEqual(model.predictive((2,)), (37, 37, 182))
        self.assertEqual(model.adaptive(1)["hits"], Q(1, 3) + Q(182, 256))
        self.assertEqual(model.scheduled((1,))["changes"], Q(2, 3))

    def test_tie_and_boundary(self):
        self.assertEqual(m.mode((4, 1, 4), 2), 2)
        self.assertEqual(m.mode((4, 1, 4), 1), 0)
        self.assertEqual(m.threshold((4, 1, 4), 2, Q()), 2)
        self.assertEqual(m.threshold((4, 1, 4), 1, Q(1, 3)), 0)
        self.assertEqual(m.threshold((4, 1, 4), 1, Q(2, 5)), 1)

    def test_no_budget(self):
        model = m.Model(3)
        value = model.adaptive(0)
        self.assertEqual(value["hits"], 1)
        self.assertEqual(value["changes"], 0)
        self.assertEqual(value["deferrals"]["prefixes"], 0)

    def test_no_final_change(self):
        model = m.Model(1)
        self.assertEqual(model.gated(Q(1, 5), 1), {"hits": Q(1, 3), "changes": 0})
        with self.assertRaises(ValueError):
            model.choices((1,), 0, 1)
