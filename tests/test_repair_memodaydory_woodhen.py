import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_woodhen as w


class Visible(unittest.TestCase):
    def test_record(self):
        for mode in ("copy", "aware", "fail", "share"):
            self.assertEqual(
                w.tv(w.law(F(0), mode, view=2), w.law(F(0), "copy", view=2)), 0
            )
