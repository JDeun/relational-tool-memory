import unittest

import rtm_repair_memorevise_layer as l
import torch


class Rank(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_hinge(self):
        mass = torch.ones(8, 2)
        for gain, penalty in [(0, 0.25), (0.5, 0), (1, 0), (-0.5, 0.5)]:
            x = torch.tensor([gain, 0, 0, -gain], dtype=torch.float32)
            y = torch.stack((x, -x), 1).flatten()
            logits = torch.stack((y / 2, -y / 2), 1)
            torch.testing.assert_close(
                l.objective(logits, mass) - l.objective(logits, mass, False),
                torch.tensor(float(penalty)),
            )

    def test_bias(self):
        y = torch.randn(16, 2)
        a = torch.ones_like(y)
        torch.testing.assert_close(
            l.objective(y, a), l.objective(y + torch.tensor([1.0, 3.0]), a)
        )

    def test_swap(self):
        y = torch.randn(8, 2)
        a = torch.ones_like(y)
        torch.testing.assert_close(
            l.objective(y, a),
            l.objective(y.reshape(4, 2, 2).flip((1, 2)).reshape(8, 2), a),
        )

    def test_width(self):
        for width in (1024, 1536, 12):

            def n(path, width=width):
                return sum(p.numel() for p in l.Reader(width, path).parameters())

            self.assertEqual(n("internal"), n("external"))
            self.assertIn(n("internal") - n("wide"), range(58))
