import unittest

import rtm_repair_memodaydory_ruddyduck as r
import torch


class Law(unittest.TestCase):
    def test_masks(self):
        self.assertTrue(torch.equal(r.encode(r.ROWS), torch.arange(16)))
        for u, v in ((1.0, 0.0), (0.0, 1.0), (0.5, 0.5)):
            mat = r.kernel(0.5, (1, 3), u, v)
            self.assertTrue(torch.equal(mat.sum(1), torch.ones(16, dtype=r.D)))

    def test_independent(self):
        d = r.ROWS.repeat_interleave(16, 0)
        y = r.ROWS.repeat(16, 1)
        self.assertIsNone(r.fit(d, y)["edge"])
