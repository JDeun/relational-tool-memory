import unittest

import rtm_repair_memodaydory_iris as r
import torch


class IrisTests(unittest.TestCase):
    def test_bound(self):
        x = torch.tensor([-0.5, 0.5, 0.0, 0.0625])
        z = r.bounded(x, torch.ones_like(x))
        self.assertEqual(z.tolist(), [0.25, 0, 0.125, 0.0625])
        self.assertTrue(r.bounded(x, x * 0).equal(x * 0))

    def test_spread(self):
        base = torch.tensor([[0.0, 0.125], [0.125, 0.0]])
        proposal = torch.full_like(base, 0.125)
        self.assertEqual(float(torch.det(proposal)), 0.0)
        self.assertGreater(float(torch.det(r.bounded(base, proposal))), 0.0)

    def test_rows(self):
        f = torch.tensor([[1, 2, 2, 3, 0, 0], [0, 1, 2, 0, 1, 4]], dtype=r.g.DT)
        data = r.a.inputs(r.g.network(703), f, f.new_tensor([1, 0]))
        t = torch.arange(116, dtype=r.g.DT).sin() * 0.4
        for key in ("stream", "bounded"):
            out = r.read(data, t, key)
            self.assertEqual(out.size(), (2, 4))
        torch.testing.assert_close(out, r.read(data, t, "stream"), rtol=0, atol=1e-10)

    def test_original(self):
        base = torch.tensor([0.2, 0.6])
        clone = base.clone()
        v = r.bounded(base, -base)
        self.assertTrue(base.equal(clone))
        self.assertFalse((base + v).equal(base))
