import unittest

import rtm_repair_memodaydory_canary as c
import torch


class TransportedCorrection(unittest.TestCase):
    def setUp(self):
        self.idx = torch.tensor([1, 0, 2])
        self.z = torch.zeros((2, 4, 3, 2), dtype=torch.double)
        self.tail = torch.zeros((2, 3, 4), dtype=torch.double)

    def test_transport_then_reimpose(self):
        z = self.z
        z[:, 0, 0, 0] = 2
        z[:, 0, 2, 0] = 1
        d = torch.zeros((2, 4), dtype=z.dtype)
        b = torch.ones((2, 4), dtype=z.dtype)
        k = torch.tensor([0.5, 0.0, 0.5], dtype=z.dtype).expand(2, 1, 4, 3)
        values = z.flatten(1)[:, self.idx]
        out = c.linear(z, d, b, k, self.idx, values)
        self.assertEqual(out[0, 0, :, 0].tolist(), [2, 0, 0.25])
        self.assertEqual(z[0, 0, 2, 0].item(), 1)

    def test_tolerance_inclusive(self):
        self.z[:, 0, 0, 0] = 5
        self.z[0, 3, 1, 1] = c.m.TOL
        self.z[1, 3, 1, 1] = 2 * c.m.TOL
        extra, skip = c.remainder(self.z, self.idx)
        self.assertEqual(skip.tolist(), [True, False])
        self.assertEqual(extra[0, 0, 0, 0].item(), 0)

    def test_score_both_decisions(self):
        old = c.m.k.g.cache.Cache(self.tail, self.z)
        amount = torch.tensor([-2, 2], dtype=self.z.dtype)
        delta = self.z.clone()
        delta[:, 0, 0, 0] = amount * c.m.STEP
        delta[1, 3, 2, 1] = 1.0
        target = old._replace(state=delta)
        truth = torch.tensor([[1, -1, 1], [1, 1, 1]])
        out = c.score(old, self.idx, amount, delta, target, truth)
        self.assertEqual(out["one_pass"], 1)
        self.assertEqual(out["unsafe_skip"], 0)
        self.assertEqual(out["fixes"], 1)
        self.assertEqual(out["checks"]["one"]["over_tolerance"], 1)
        for name in ("correct", "undo", "redo", "selective"):
            self.assertEqual(out["checks"][name]["state"], 0)
            self.assertEqual(out["checks"][name]["prediction"], 0)
        stats = c.combine([out, out])
        self.assertEqual(stats["checks"]["one"]["state"], 1)
        self.assertEqual(stats["checks"]["one"]["over_tolerance"], 2)

    def test_checkpoint_work(self):
        self.assertEqual(c.work(0)["replay_full_steps"], 8)
        self.assertEqual(c.work(3)["difference_linear_steps"], 7)
        self.assertEqual(c.work(3)["difference_projection_steps"], 15)

    def test_nonfinite_correction(self):
        self.z[1, 3, 1, 0] = torch.inf
        with self.assertRaises(ArithmeticError):
            c.remainder(self.z, self.idx)
