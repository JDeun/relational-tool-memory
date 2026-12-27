import unittest

import rtm_repair_memodaydory_stormpetrel as s
import torch


class Conditional(unittest.TestCase):
    def test_projections(self):
        x = torch.tensor(
            [[[4.0], [4.0]], [[0.0], [-2.0]], [[4.0], [4.0]], [[4.0], [-4.0]]],
            dtype=s.g.D,
        )
        v = torch.tensor(
            [[1.0, 2.0], [2.0, -1.0], [2.0, -1.0], [2.0, -1.0]], dtype=s.g.D
        )
        est = torch.ones(1, dtype=s.g.D)
        out = s.select(x, est, s.y.KNOWN[0], v)
        self.assertEqual(out.first.tolist(), [False, True, True, True])
        self.assertEqual(out.active.tolist(), [False, False, True, True])
        self.assertEqual(out.decision.tolist(), [True, True, False, True])
        for prob in [s.y.KNOWN[2], s.y.PRIOR, s.y.KNOWN[1]]:
            result = s.select(x, est, prob, v)
            direct = sum(
                (s.y.likelihood(x, est, d) @ prob) * v[:, j]
                for j, d in enumerate((-1, 1))
            )
            self.assertTrue(torch.equal(result.decision, direct > 0))

    def test_empty_read(self):
        v = torch.tensor([[2.0, 1.0]], dtype=s.g.D)
        x = v.new_zeros(1, 2, 8)
        out = s.select(x, x[0, 0], s.y.KNOWN[2], v)
        self.assertEqual(len(out.w), 0)
        self.assertTrue(out.decision.item())
