import unittest

import numpy as np
import rtm_repair_memodaydory_peachrail as t
import torch


class Sites(unittest.TestCase):
    def test_pair(self):
        d, _ = t.g.draw_panel(np.random.default_rng(88107), 0, 6, shots=1)
        a, b = t.features(d, np.ones((6, 4)) * 0.25)
        self.assertEqual(int(a.sum()), 12)
        self.assertEqual(int(b.sum()), 0)
        self.assertTrue(torch.equal(a[:, :, :4], a[:, :, [5, 4, 7, 6]]))

    def test_mask(self):
        class Net:
            def layer(self, h, i):
                return h * 2

        base = t.backbone(Net())
        x = torch.ones((2, 4, 8), dtype=base[1][0].dtype)
        p = [torch.eye(8, dtype=x.dtype)] * 2
        for m in t.MODES[:3]:
            s = t.state(base, (x, x[:, 0]), p, m, (0, 0))
            self.assertTrue(torch.equal(s, base[1][2][:, -1].expand_as(s)))
