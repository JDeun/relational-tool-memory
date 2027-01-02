import unittest

import rtm_repair_memodaydory_copperprion as c
import torch


class Product(unittest.TestCase):
    def test_symmetric(self):
        x = torch.arange(9.0).reshape(3, 3) - 4
        y = x.T
        self.assertTrue(torch.equal(c.product(x, y), c.product(y, x)))
        self.assertTrue(torch.equal(c.product(x, y), -c.product(-x, -y)))
        self.assertTrue(torch.equal(c.product(x, x * 0), x))

    def test_order(self):
        x = torch.ones(8)
        self.assertTrue((c.product(x, x) > 2 * x).all())
        self.assertTrue((c.product(2 * x, -x) < x).all())
