import unittest

import rtm_repair_memodaydory_oilbird as o
import torch


class Types(unittest.TestCase):
    def test_accumulate(self):
        h = torch.ones(1, 2, 3, dtype=o.D)
        record = o.Record(
            None,
            h,
            h,
            torch.tensor([[[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]]], dtype=o.D),
            torch.tensor([[[0, 1, 2], [0, 2, 0]]]),
        )
        self.assertEqual(o.accumulate(record).tolist(), [[[1, -1, 1], [0, 0, 1]]])
        self.assertEqual(
            o.accumulate(o.s.damage(record)).tolist(), [[[-1, -1, 1], [0, 0, 1]]]
        )

    def test_cancel(self):
        state = torch.tensor([[1.0, 1.0, 3.0], [0.0, 0.0, 1.0]], dtype=o.D)
        self.assertTrue((o.posterior(state, 0.125) == 0).all())
        torch.testing.assert_close(o.pool(state).sum(1), state.sum(1))

    def test_initial(self):
        net = o.setup(18101389)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 436)
        self.assertEqual(net.route(torch.ones(1, 3, dtype=o.D)).item(), 0.0)
