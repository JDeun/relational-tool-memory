import unittest

import rtm_repair_memodaydory_tulipthrush as t


class Parity(unittest.TestCase):
    def test_witness(self):
        q = t.Q(1, 2)
        self.assertEqual(t.moments(q, q, q, 1, -1), -t.Q(1, 8))
