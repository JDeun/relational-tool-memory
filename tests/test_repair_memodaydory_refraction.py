import unittest

import rtm_repair_memodaydory_refraction as r
import torch


class RefractionTests(unittest.TestCase):
    def test_read_selected_only(self):
        bits = torch.tensor([0, 1, 2, 0])
        secret = torch.tensor([42, 0, 1, 1])
        mask = torch.tensor([False, True, True, False])
        v = r.evidence(bits, secret, mask)
        self.assertEqual(v.tolist(), [0.72, 1.0, -1.0, 0.72])

    def test_report(self):
        bit = torch.tensor([0, 1])
        reports = [r.deliver(bit, torch.Generator().manual_seed(33)) for _ in range(2)]
        self.assertTrue(reports[0].equal(reports[1]))

    def test_undo(self):
        x = {"answer": torch.tensor([1, 0])}
        y = {"answer": torch.tensor([1, 1])}
        mask = torch.tensor([False, True])
        self.assertEqual(r.compare([x, y, x, y], mask)["answer"], 1)
        with self.assertRaises(ArithmeticError):
            r.compare([x, y, x, y], ~mask)

    def test_score(self):
        z = torch.tensor([False, True])
        t = {"answer": torch.tensor([3, 0]), "buy": z, "probe": z}
        old = {**t, "answer": torch.tensor([1, 1])}
        vals = r.counts(t, old, t, torch.tensor([3, 1]), "joint").sum(0)
        self.assertEqual(vals[:9].tolist(), [2, 1, 1, 3, 1, 1, 1, 1, 1])
