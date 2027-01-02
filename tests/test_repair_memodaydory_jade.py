import unittest

import rtm_repair_memodaydory_jade as j
import torch


class TestJade(unittest.TestCase):
    def test_source(self):
        x = j.features(torch.tensor([1, 41]))
        self.assertEqual(x[:, 3:].argmax(1).tolist(), [0, 4])

    def test_no_source(self):
        x = j.features(torch.tensor([5, 45]))
        self.assertTrue(torch.equal(x[0], x[1]))

    def test_neutral(self):
        ctx = j.q.context(43, 1)
        v = j.distributed(
            ctx, j.features(torch.tensor([1])), torch.zeros(82, dtype=j.u.DT), "gated"
        )
        self.assertEqual(v.strength.item(), 1)
        self.assertEqual(v.prediction.tolist(), [[0.5, 0.5]])

    def test_mask(self):
        ctx = j.q.context(52, 1)
        v = j.distributed(
            ctx,
            j.features(torch.tensor([44])),
            torch.ones(73, dtype=j.u.DT),
            "fixed",
            "drop",
        )
        self.assertTrue(torch.equal(ctx.previous.state, v.late))
