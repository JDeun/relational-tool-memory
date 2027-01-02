"""Small hand examples for FIRETAIL."""

import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_firetail as m
import torch


class Hand(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(m.sign_test(0, 0), 1)
        self.assertEqual(m.sign_test(6, 0), F(1, 32))
        self.assertEqual(m.sign_test(1, 5), F(7, 32))
        self.assertEqual(m.sign_test(3, 3), 1)

    def test_partition(self):
        x = torch.tensor([True, True, False, False])
        y = torch.tensor([True, False, True, False])
        rows = m.split_edit(
            {"write": x, "saturated": y}, {"write": y, "saturated": ~x}, x, y
        )
        self.assertEqual(rows["trueStop"]["write"]["fixed"], 1)
        self.assertEqual(rows["wrongStop"]["write"]["lost"], 1)
        self.assertEqual(rows["bothStop"]["delta"], -1)
        self.assertEqual(rows["all"]["size"], 4)

    def test_extra_controls(self):
        d = torch.eye(8, dtype=m.s.DT)[1]
        x = m.s.sample(55, 10, d)
        fields = m.a.read(x.x, d, torch.linspace(-1, 1, 10, dtype=m.s.DT))
        models = (x.x.new_zeros(2), x.x.new_zeros(5))
        for scores in m.extra_read(fields, models).values():
            self.assertTrue(torch.equal(scores[fields.stop], fields.value[fields.stop]))
            self.assertEqual(int(torch.count_nonzero(scores[~fields.stop])), 0)
