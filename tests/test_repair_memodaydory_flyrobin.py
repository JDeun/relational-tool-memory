import unittest

import rtm_repair_memodaydory_flyrobin as f
import torch


class Checks(unittest.TestCase):
    def setUp(self):
        axes = f.t.geometry(5102799, 30)
        self.frame = f.t.Basis(axes, f.t.normalize(axes.sum(0)))
        self.data, self.ask, _ = f.t.world(5102798, 5, axes)
        p = torch.ones(32, 4, 2, dtype=f.g.D) / 2
        p[:, 0, 0] = 1
        p[:, 0, 1] = 0
        self.table = p, torch.zeros_like(p) + 0.25

    def test_read(self):
        m, v = f.s.possibilities(self.frame, self.table, self.data, f.s.PRIOR)
        action = f.w.act(m, v)
        e = f.w.read(m, v, action, self.ask(action))
        x, err = f.encode(self.data, self.frame, m, v, e)
        self.assertLess(err, 1e-12)
        delta = x - self.data.x
        projection = (delta @ self.frame.shared)[:, :, None] * self.frame.shared
        torch.testing.assert_close(delta, projection)

    def test_independent(self):
        net = f.g.Dory(*f.g.fixture(5102797, 1, 2)[:2])
        args = (net, self.frame, self.table, self.data, self.ask, f.s.PRIOR)
        left = f.forward(*args, "write")
        right = f.forward(*args, "expanded")
        self.assertLess(f.g.maximum(left[2], right[2]), 1e-9)

    def test_aggregation(self):
        data = {
            law: {"x": {"correct": 100 * i, "pairs": 0, "price": 0, "net": 100 * i}}
            for i, law in enumerate(f.s.NAMES)
        }
        self.assertEqual(f.average(data, 1)["x"]["correct"], 75.0)
