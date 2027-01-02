import unittest

import rtm_repair_memodaydory_gildedpitta as m


class Upper(unittest.TestCase):
    def test_bound(self):
        self.assertEqual(m.bound((1, 0)), 4)
        self.assertEqual(m.bound((-2, 5)), 6)

    def test_match(self):
        self.assertEqual(m.study()["rank"], 6)
