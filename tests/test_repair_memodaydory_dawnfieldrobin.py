import unittest

import rtm_repair_memodaydory_dawnfieldrobin as own
import torch


class Check(unittest.TestCase):
    def test_service(self):
        z = own.study(range(356566001, 356566002))
        self.assertLess(max(z["errors"]), 1e-10)
        self.assertEqual(len(z["gold"]), 8)
        self.assertEqual(len(z["trust"][0]), 20)

    def test_control(self):
        d = torch.float64
        p = torch.zeros(1, 2, 2, 10, 2, dtype=d)
        p[:, :, 0, 2, 0] = 0.4
        p[:, :, 1, 7, 1] = 0.6
        x = torch.zeros((1, 2, 14), dtype=d)
        mask = torch.tensor([[[True], [False]]])
        tabs = torch.eye(4, dtype=d).repeat(5, 1)[None, None].expand(1, 2, -1, -1)
        z = own.Frame(x, p, p, mask, tabs)
        g = torch.tensor(
            [[[[1.0, 0.0], [0.0, -1.0]], [[0.0, 1.0], [1.0, 0.4]]]], dtype=d
        )
        for h in (-g, g):
            for val in (0.0, 0.4, 1.0):
                w = torch.full((1, 2), val, dtype=d)
                fast = own.folded(z, p, g, h, w)
                slow = val * own.tilted(z, p, g) + (1 - val) * own.tilted(z, p, h)
                self.assertLess(own.agree(fast, slow), 1.0e-10)
