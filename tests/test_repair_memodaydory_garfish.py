import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_garfish as g


class GarfishTest(unittest.TestCase):
    def test_transition_after_response(self):
        self.assertEqual(g.replay([1]), (("A",), (F(1, 2), F(110, 192))))
        self.assertEqual(g.replay([0])[1][-1], F(18, 64))

    def test_product_order(self):
        a, b = g.leaf("A", 1), g.leaf("B", 0)
        self.assertNotEqual(g.then(a, b), g.then(b, a))
        self.assertEqual(g.then(a, g.IDENTITY), a)
        self.assertEqual(g.then(g.IDENTITY, b), b)
        self.assertEqual(
            g.Intervals("AB", (1, 0)).belief(), g.replay((1, 0), "AB")[1][-1]
        )

    def test_command_drift_and_recovery(self):
        bits = (1, 0, 1)
        case, work = g.edit(bits, 0, *g.replay(bits))
        self.assertNotEqual(case["commands"], case["wrong_commands"])
        self.assertNotEqual(case["proper"], case["wrong"])
        self.assertEqual(case["stored"], 7)
        self.assertEqual(work["withdraw_products"], 2)
        self.assertEqual(work["reapply_leaves"], 1)

    def test_last_edit_does_not_rewrite_commands(self):
        bits = (0, 1, 0)
        case, work = g.edit(bits, 2, *g.replay(bits))
        self.assertEqual(case["gap"], "0")
        self.assertEqual(work["correct_suffix_steps"], 1)
        self.assertEqual(work["correct_full_steps"], 3)


if __name__ == "__main__":
    unittest.main()
