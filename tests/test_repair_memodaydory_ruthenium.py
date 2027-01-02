import unittest

import rtm_repair_memodaydory_ruthenium as r
import torch


class Ruthenium(unittest.TestCase):
    def test_odd(self):
        self.assertTrue(
            torch.equal(r.inputs(torch.tensor(r.c.GRID), True), r.m.features(r.c.GRID))
        )

    def test_sources(self):
        data = torch.tensor([[2, 2, -1], [-2, 2, -1]], dtype=r.DT)
        x = r.writes(r.inputs(data, False), torch.ones(105, dtype=r.DT))
        self.assertTrue(torch.equal(x[0, [1, 3]], x[1, [1, 3]]))
        self.assertTrue(torch.equal(x[0, [0, 2]], -x[1, [0, 2]]))

    def test_draw(self):
        n, v = r.sample(23, 112)
        self.assertEqual(int(n.sum()), 112)
        self.assertTrue(bool((v.abs() <= n[:, None]).all()))

    def test_cleanup(self):
        totals = torch.tensor([[0, 0, -1]], dtype=r.DT)
        x = r.inputs(totals, True)
        self.assertTrue(bool((x != 0).all()))
        self.assertEqual(int(totals.sum()), -1)

    def test_reverse(self):
        stack = r.t.make(75)
        w = r.c.initialize(87, "site0")[:105]
        x = torch.tensor([[1, 3, 1], [-3, -1, 1]], dtype=r.DT)
        scores = [r.infer(stack, "split", x, w, direct=k) for k in (False, True)]
        torch.testing.assert_close(*scores, atol=1e-10, rtol=0)
