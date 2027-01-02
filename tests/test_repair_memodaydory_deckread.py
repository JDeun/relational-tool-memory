import unittest

import rtm_repair_memodaydory_deckread as dr
import torch


class DeckReadTests(unittest.TestCase):
    def test_transport(self):
        # Independent odds, strongly anti-correlated with high marginals, and positive.
        t = torch.tensor([[0.2, 0.9], [0.9, 0.9], [0.5, 0.5]], dtype=torch.float64)
        j = t.new_tensor([[1, 1, 1, 1], [1, 10, 10, 1], [2, 1, 1, 2]])
        a, b, c, d = dr.transport(t.logit(), j).unbind(1)
        torch.testing.assert_close(c + d, t[:, 0])
        torch.testing.assert_close(b + d, t[:, 1])
        torch.testing.assert_close(a * d / (b * c), t.new_tensor([1, 0.01, 4]))
        self.assertTrue((torch.stack((a, b, c, d)) >= 0).all())

    def test_sign_and_correction(self):
        ref = torch.tensor([[[[0, 1], [1, 0], [0, 0]]]], dtype=torch.uint8)
        flip = dr.orientation(ref)
        self.assertTrue(flip.item())
        ev = torch.tensor(
            [[[[[0, 1]], [[0, 0]], [[0, 0]], [[1, 1]]]]], dtype=torch.uint8
        )
        self.assertEqual(
            dr.observe(ev[:, :, :3], flip).tolist(), [[[-1.0, 1.0, 1.0, -1.0]]]
        )
        self.assertEqual(dr.observe(ev[:, :, 3:], flip).item(), 1.0)
        self.assertEqual(
            dr.observe(ev[:, :, :3], ~flip).tolist(), [[[1.0, -1.0, -1.0, 1.0]]]
        )

    def test_late_prefix(self):
        cfg, w, _ = dr.cw.fixture(3238)
        net = dr.cw.Dory(cfg, w, dr.cw.recurrent)
        x = torch.arange(4 * 20 * 8, dtype=torch.float64).reshape(4, 20, 8) / 100
        p = dr.Prefix(net, x)
        full = dr.Prefix(net, x).dense(x[:, None, -1])[:, 0]
        for ids, n in (([1, 1, 3], 2), ([0, 1, 1, 2], 4)):
            i = torch.tensor(ids)
            torch.testing.assert_close(p.sparse(i, x[i, -1]), full[i])
            self.assertEqual(p.size, n)
            self.assertEqual(p.retained(), 4 * 8 + n * (3 * 48 + 4 * 3 * 2) * 8)
