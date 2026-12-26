import unittest

import rtm_repair_memodaydory_slipway as s
import torch


class TestSlipway(unittest.TestCase):
    def test_masks_only_last_setting(self):
        t = s.w.hypotheses(
            torch.tensor([[[-1, 1, 1], [-1, -1, 1]]], dtype=torch.double)
        )[0]
        d = s.w.Design(None, (2 * t[:, 0] + t[:, 1]) / 3, s.w.code(t), None, None, None)
        z = s.mask(d)
        self.assertEqual(z.code[:, 3].tolist(), [0.0] * 4)
        self.assertTrue(torch.equal(z.code[:, :3], d.code[:, :3]))
        self.assertTrue(torch.equal(z.index, d.index))
        self.assertEqual(d.index[:, 3].tolist(), [0, 1, 2, 3])
        self.assertTrue(torch.equal(z.code, z.code[:1].expand_as(z.code)))

    def test_preserve_roles(self):
        a = torch.tensor(
            [[[-1, 1, 1], [-1, -1, 1]], [[-1, 1, 1], [-1, 1, -1]]], dtype=torch.double
        )
        t = s.w.hypotheses(a)[:, 0]
        d = s.w.Design(None, (2 * t[:, 0] + t[:, 1]) / 3, s.w.code(t), None, None, None)
        self.assertFalse(torch.equal(*s.mask(d).code))
