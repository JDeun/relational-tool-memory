import unittest

import rtm_repair_memodaydory_elmjay as s


class Copy(unittest.TestCase):
    def test_modes(self):
        t = s.study()
        self.assertEqual(t["raw"]["cross"], ["0"] * 3)
        self.assertEqual(t["adjusted"]["cross"], ["1"] * 3)
        self.assertNotEqual(t["adjusted"]["answer"], t["split"]["answer"])
