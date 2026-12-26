import unittest

import rtm_repair_memodaydory_ruchbah as r
import torch


class TestRuchbah(unittest.TestCase):
    def test_ignore(self):
        ids = 5 * torch.arange(8)
        self.assertTrue(torch.equal(r.inputs(ids, 0), r.inputs(ids, 1)))

    def test_share(self):
        ids = torch.arange(40)
        self.assertTrue(torch.equal(r.inputs(ids, 0)[:, :3], r.inputs(ids, 1)[:, :3]))

    def test_two(self):
        self.assertEqual(
            r.inputs(torch.tensor([4]), 0.25).tolist()[0][3:],
            [0, 0, 0, 0.75, 0, 0, 0, 0.25],
        )

    def test_delta(self):
        ids = torch.arange(5)
        t = torch.arange(73, dtype=r.u.DT)
        vals = [r.update(r.inputs(ids, p), t)[1] for p in (0, 0.5, 1)]
        self.assertTrue(torch.equal(vals[0] + vals[2], 2 * vals[1]))
        self.assertEqual(vals[1][0].abs().sum().item(), 0)
