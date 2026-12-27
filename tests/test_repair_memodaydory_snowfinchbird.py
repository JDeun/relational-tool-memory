import unittest

import rtm_repair_memodaydory_snowfinchbird as s


class Values(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(s.risk((5, 5, 10)), 30)
        self.assertEqual(s.risk((5, 5, 10), True), 20)

    def test_known(self):
        self.assertEqual(len(s.groups(True)[0]), 19)
