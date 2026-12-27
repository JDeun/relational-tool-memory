import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_guineafowl as r


class Changed(unittest.TestCase):
    def test_no_copy(self):
        self.assertEqual(r.assess(*r.build(d=F(0)))["mae"], "0")
        self.assertEqual(r.build(d=F(1), aware=True), r.build(d=F(0), shared=F(1)))
