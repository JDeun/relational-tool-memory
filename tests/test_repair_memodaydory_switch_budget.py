import unittest

from rtm_repair_memodaydory_switch_budget import arithmetic, one


class StopCost(unittest.TestCase):
    def test_boundary(self):
        for n in (1, 24, 192, 10000):
            k = arithmetic(n, 0)["strictBreakEven"]
            self.assertLess(arithmetic(n, k)["extraMACs"], 0)
            self.assertGreaterEqual(arithmetic(n, k - 1)["extraMACs"], 0)
        self.assertEqual(arithmetic(192, 0)["twoFullGramBytes"], 144 * 2**20)

    def test_flags(self):
        y = [[True] * 24 for _ in range(8)]
        groups = [
            [[True, False, True, True, True] for _ in range(24)] for _ in range(8)
        ]
        m = one(groups, y)
        self.assertEqual(m["byTool"], [24] * 8)
        self.assertTrue(m["valid"])
        groups[0][0][0] = False
        self.assertEqual(one(groups, y)["certified"], 191)
        groups[0][1][2] = False
        self.assertEqual(one(groups, y)["wrong"], 1)
        groups[0][3][3] = False
        self.assertEqual(one(groups, y)["failedBounds"], 1)
        self.assertFalse(one(groups, y)["valid"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            arithmetic(0, 0)
        with self.assertRaises(ValueError):
            arithmetic(2, 3)
        with self.assertRaises(ValueError):
            one([], [])
