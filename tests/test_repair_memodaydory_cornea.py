import unittest

import rtm_repair_memodaydory_cornea as z
import torch


class CorneaTests(unittest.TestCase):
    def test_rank(self):
        x = z.n.tensor([[[1, 2], [2, 4], [0, 0]], [[2, 0], [0, 3], [1, 1]]])
        self.assertEqual(z.rank2(x).tolist(), [False, True])

    def test_audit(self):
        a, b = z.selected(
            torch.tensor([[True, False, True]]),
            torch.tensor([0, 1, 2]),
            torch.tensor([1, 88, 0]),
            torch.zeros(3, dtype=torch.long),
        )
        self.assertEqual(a.tolist(), [True, False, True])
        self.assertEqual(b.tolist(), [4, 1, 3])

    def test_control(self):
        model = {"selection": {"F": {"bounded": {"keep": True}}}}
        self.assertEqual(z.final_key(model, "stream", "F"), "stream")
        model["selection"]["F"]["bounded"]["keep"] = False
        self.assertEqual(z.final_key(model, "stream", "F"), "quadratic")

    def test_zero(self):
        z0 = z.n.tensor([[[0, 0], [0, 0], [0, 0]]])
        self.assertFalse(z.rank2(z0).any())
