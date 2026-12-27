import unittest

import rtm_repair_memodaydory_parula as p
import torch


class MomentTests(unittest.TestCase):
    def test_equations(self):
        t = p.solve(0.5, 0.2, 0.14)
        self.assertAlmostEqual(t.now, mathval(0.5, 0.2, 0.14))
        self.assertAlmostEqual(p.solve(0.5, 0.125, 0.25 * (2 + 0.125) / 3).redraw, 0.5)
        self.assertEqual(p.solve(0.5, -0.1, -0.1).redraw, 1.0)

    def test_visits(self):
        a = torch.tensor([[1.0, -1.0, 1.0], [-1.0, -1.0, -1.0]], dtype=p.b.D)
        x = torch.stack((a, torch.ones_like(a)), 2)
        visits = []

        def request(j, n):
            self.assertEqual(j.tolist(), [1, 0])
            visits.append(n.tolist())
            return torch.ones(2, 2, dtype=p.b.D)

        p.repeat(p.b.Observed(x, None), request)
        self.assertEqual(visits, [[0, 0], [1, 1]])


def mathval(u, m, l):
    return 6 * l / ((u * u * m * m + 24 * l) ** 0.5 + u * m)
