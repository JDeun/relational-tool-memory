import unittest
from fractions import Fraction as Q
from unittest.mock import patch

import rtm_repair_memodaydory_lentil as l


class Stopping(unittest.TestCase):
    def test_pair_cost(self):
        self.assertEqual(l.fee((2, 3), 1) * 32, l.m.SCALE * 80)

    def test_constant(self):
        with patch.object(l.m, "terminal", lambda w: l.m.SCALE * sum(w) // 4):
            result = l.evaluate(2)
        for row in result["plans"].values():
            for entry in row.values():
                self.assertIsNone(entry["tree"])
                self.assertEqual(Q(entry["net"]), Q(1, 4))

    def test_fixed_tree(self):
        with patch.object(l.m, "terminal", sum):
            tree, mass = l.fixed(l.m.ROOT, 3, 2)
        self.assertEqual(tree, [3, [3, None, None], [3, None, None]])
        self.assertEqual(mass, 7 * 16**2)
