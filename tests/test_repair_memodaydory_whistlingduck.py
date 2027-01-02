import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_whistlingduck as t


class Marginal(unittest.TestCase):
    def test_flat(self):
        self.assertIn(Q(1, 2), t.probs(Q(1, 2)))
        self.assertEqual(t.hits(Q(1, 8)), Q(7, 8))
