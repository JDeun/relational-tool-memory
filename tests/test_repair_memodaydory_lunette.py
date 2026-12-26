import unittest

import rtm_repair_memodaydory_lunette as l
import torch


class LunetteTest(unittest.TestCase):
    def test_equal(self):
        x = torch.zeros(3, 4, dtype=torch.double)
        for kind in l.c.KINDS:
            ans = l.calibrate(x, x, kind, x)
            for val in ans.values():
                self.assertEqual(val["alpha"], 0)

    def test_actions(self):
        m = torch.tensor([[1 / 64, 0, 0, 0], [0, 1 / 64, 0, 0]], dtype=torch.double)
        self.assertEqual(l.margin(m, "F").tolist(), [0.0, 1 / 128])
        self.assertEqual(l.margin(m, "Z").tolist(), [1 / 128, 0.0])

    def test_mask(self):
        x = torch.tensor([0.0, 1 / 256, 1 / 64])
        self.assertEqual(l.include(x, 1, 1 / 256).tolist(), [True, True, False])
        self.assertFalse(bool(l.include(x, 0, None).any()))
