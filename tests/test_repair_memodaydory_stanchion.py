import unittest

import rtm_repair_memodaydory_stanchion as s
import torch


class StanchionTests(unittest.TestCase):
    def test_fair(self):
        q = torch.full((1, 4), 0.25, dtype=torch.float64)
        t = q.new_tensor([s.cw.br.XOR, s.cw.br.OR, s.cw.br.A])[None] * 2 - 1
        a, b = s.interval(q, t)
        self.assertEqual(a.tolist(), [[-1.0, 0.0, 0.0]])
        self.assertEqual(b.tolist(), [[1.0, 1.0, 0.0]])
        self.assertEqual(
            s.limit(q.new_tensor([[2.0, -1.0, 1.0]]), a, b).tolist(), [[1.0, 0.0, 0.0]]
        )

    def test_constant(self):
        q = torch.eye(4, dtype=torch.float64)
        t = q.new_tensor([s.cw.br.XOR, s.cw.br.OR])[None].expand(4, -1, -1) * 2 - 1
        a, b = s.interval(q, t)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a, s.j.direct(q, t)))

    def test_mixed_batch(self):
        torch.set_num_threads(1)
        q = torch.tensor(
            [[0.25, 0.25, 0.25, 0.25], [0.9, 0.02, 0.02, 0.06]], dtype=torch.float64
        )
        t = q.new_tensor([s.cw.br.XOR, s.cw.br.A])[None].expand(2, -1, -1) * 2 - 1
        lo, hi = s.interval(q, t)
        c = {"compact": s.sp.prior(), "compactAlpha": q.new_ones(4)}
        z = s.early(
            s.fit.network(7741), c, q.new_zeros(2, 3, 8), q, t, lo, hi, s.j.direct(q, t)
        )
        self.assertEqual([z[k] for k in ("fixed", "both", "read")], [3, 1, 1])
