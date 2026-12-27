import unittest

import rtm_repair_memodaydory_woodchat as w
import torch


class Control(unittest.TestCase):
    def test_copy(self):
        x = torch.tensor([[1.0, -1.0, -1.0], [1.0, -1.0, -1.0]], dtype=w.l.D)
        d, c = w.calibrate([x, -x, x])
        self.assertEqual(d.tolist(), [1, -1, -1])
        self.assertTrue(c)

    def test_group(self):
        x = torch.tensor([[1.0, 1.0, 1.0]], dtype=w.l.D)
        d = torch.ones(3)
        p, split = w.estimate([x, -x], d, False, "adaptive")
        self.assertTrue(split)
        q, _ = w.estimate([x, -x], d, False, "stratified")
        self.assertTrue(torch.equal(p, q))
        self.assertGreater(float(p[0]), float(p[1]))
