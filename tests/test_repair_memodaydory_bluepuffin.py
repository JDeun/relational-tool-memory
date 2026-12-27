import unittest

import rtm_repair_memodaydory_bluepuffin as p


class Conditional(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(p.trial((0, 0, 1))["n"], [None] * 3)
