import unittest

import rtm_repair_memodaydory_cranesbill as c


class Equalities(unittest.TestCase):
    def test_eight(self):
        q = c.Q(1, 8)
        self.assertEqual(
            c.statistics(q, c.Q(0)), (c.Q(1, 64), c.Q(21, 64), c.Q(42, 64))
        )
        self.assertIsNone(c.recover(c.Q(0), c.Q(0)))

    def test_square(self):
        self.assertEqual(c.positive_root(c.Q(16, 49)), c.Q(4, 7))
