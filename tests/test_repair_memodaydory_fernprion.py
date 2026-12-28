import unittest

import rtm_repair_memodaydory_fernprion as t


class Membership(unittest.TestCase):
    def test_uniform(self):
        self.assertEqual(t.chance(6, 1, 0), t.chance(6, 1, 1))
        self.assertNotEqual(t.chance(6, 2, 0), t.chance(6, 2, 1))
