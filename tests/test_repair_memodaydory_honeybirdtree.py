import unittest

import rtm_repair_memodaydory_honeybirdtree as h


class FalseTransfer(unittest.TestCase):
    def test_late(self):
        x = h.trial(1, 1)["repair"]
        self.assertEqual(x["late"], x["never"])
        self.assertLess(x["now"]["loss"], x["late"]["loss"])
