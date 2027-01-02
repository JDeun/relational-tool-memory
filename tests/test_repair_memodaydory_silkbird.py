import unittest

import rtm_repair_memodaydory_silkbird as s


class Dependence(unittest.TestCase):
    def test_full(self):
        t = s.trial((7, 3, 1, 1), 2, 2)
        self.assertEqual(t["fixed"], t["full"])
        self.assertEqual(t["keep"], "2")

    def test_even(self):
        self.assertEqual(s.trial((3, 3, 3, 3), 1, 1)["change"], "0")
