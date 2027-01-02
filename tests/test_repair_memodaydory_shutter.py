import unittest

import rtm_repair_memodaydory_shutter as s
import torch


class ShutterTests(unittest.TestCase):
    def test_report_posterior(self):
        v = s.n.tensor([[0, 0, 0, 0, 0, 0.25, 0, 0, 0]])
        m, p = s.posterior(v)
        self.assertAlmostEqual(float(m[0, 0, 0]), 0.18)
        self.assertEqual(float(m[0, 3, 0]), 0.25)
        self.assertEqual(float(p.sum()), 1.0)
        self.assertEqual(float(p[0, 1].sum()), 7 / 32)

    def test_degenerate(self):
        mu = s.n.tensor([[0.125, 0.5, -0.25, 0.75]])
        m, w = s.posterior(torch.cat((mu, s.n.tensor([[1]]), mu), 1))
        self.assertFalse(w[:, :, 1].any())
        torch.testing.assert_close(m[:, :4], mu[:, None].expand(1, 4, 4))

    def test_cost(self):
        z = s.n.tensor([[0] * 9])
        m, w = s.posterior(z)
        a = z[:, :3]
        out = s.evaluate(
            s.d.policy(m, "F"), m, w, "F", s.d.decisions(a, a), s.n.tensor([1])
        )
        self.assertEqual(out["never"][4], 0.5 - 1 / 128)
        self.assertEqual(out["always"][4], 0.5 - 2 / 128)
        self.assertEqual(out["disagree"][3], 7 / 32)

    def test_exact_disagreement(self):
        z = s.n.tensor([[0, 0, 0, 0, 0, 1, 0, 0, 0]])
        m, w = s.posterior(z)
        _, no, yes = s.utilities(s.d.policy(m, "F"), m, w, "F")
        self.assertEqual(float(no[0, 1, 3]), 0.5)
        self.assertEqual(float(yes[0, 1, 3]), 1 - 1 / 128)
