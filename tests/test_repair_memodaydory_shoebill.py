import unittest

import rtm_repair_memodaydory_shoebill as b
import torch


class Bounds(unittest.TestCase):
    def test_zero(self):
        z = torch.ones(1, 4, 5, dtype=b.D)
        x = torch.full((1, 4), 0.125, dtype=b.D)
        w = torch.ones(5, dtype=b.D)
        pred, cache, used = b.select(x, z, w, "mass")
        self.assertFalse(bool(pred))
        self.assertEqual(int(used), 0)
        x[0, 2] = 0.6
        pred, _, more = b.select(x, z, w, "mass", cache)
        self.assertTrue(bool(pred))
        self.assertEqual(int(more), 1)

    def test_eight(self):
        g = torch.Generator().manual_seed(41009999)
        for k in (2, 3):
            cal = b.t.calibrate(g, b.TOOLS, k=k)
            obs = b.make(g, k, cal, torch.arange(8), torch.ones(5, dtype=b.D), b.TOOLS)
            self.assertEqual(
                obs["e"].tolist(), torch.arange(8).repeat_interleave(2).tolist()
            )
            self.assertTrue(torch.equal(obs["params"], cal[obs["e"]]))
