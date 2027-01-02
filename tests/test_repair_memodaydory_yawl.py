import unittest

import rtm_repair_memodaydory_yawl as y
import torch


class YawlTest(unittest.TestCase):
    def test_order(self):
        x = y.k.GRID.new_tensor(
            [[2, 0, 1, 1, 0, 4], [1, 1, 1, 1, 0, 4], [0, 0, 0, 4, 0, 4]]
        )
        a, y1 = y.canonical(x)
        b, y2 = y.canonical(y.mirror(x))
        self.assertEqual(y1.tolist(), [-1.0, 1.0, 0.0])
        self.assertTrue(y1.equal(-y2))
        self.assertTrue(a.equal(b))
        self.assertTrue(a.equal(y.canonical(a)[0]))

    def test_even_case(self):
        x = y.k.GRID.new_ones((2, 6))
        _, s = y.canonical(x)
        self.assertEqual(int(s.abs().sum()), 0)
        torch.testing.assert_close(y.k.posterior(x), s)

    def test_laws(self):
        x = y.k.GRID
        torch.testing.assert_close(y.k.laws(-x), y.mirror(y.k.laws(x)))

    def test_fixed_margins(self):
        x = y.k.GRID.new_tensor([[0, 2, 0, 1, 2, 3]])
        self.assertTrue(y.mirror(y.mirror(x)).equal(x))
        self.assertTrue(x[:, :3].sum().equal(y.mirror(x)[:, :3].sum()))
