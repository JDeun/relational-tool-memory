import unittest

import rtm_repair_memodaydory_cragriverfinch as m
import torch


class IncomingEvidence(unittest.TestCase):
    def test_marginals(self):
        joint = torch.tensor(
            [[[0.0, 0.6, 0.0], [0.0, 0.3, 0.1], [0.0, 0.0, 0.0]]], dtype=torch.float64
        )
        w = joint.sum(2)
        r = w * w.new_tensor([[1.0, -0.5, 0.0]])
        v, u = m.arrive479(joint, w, r, True, "live")
        torch.testing.assert_close(v, w.new_tensor([[0.0, 0.9, 0.1]]))
        torch.testing.assert_close(u, w.new_tensor([[0.0, 0.45, -0.05]]))
        a, b = m.arrive479(joint, w, r, True, "unlink")
        torch.testing.assert_close(a, v)
        torch.testing.assert_close(b, w.new_tensor([[0.0, 0.36, 0.04]]))
        torch.testing.assert_close(b.sum(1), r.sum(1))
        self.assertLess(u.abs().sum().item(), r.abs().sum().item())

    def test_recurrence(self):
        data = m.study(range(454566001, 454566002))
        self.assertEqual(data["switch"]["method"], "arrival")
        self.assertLess(max(data["errors"]), 1.0e-10)
        self.assertEqual(len(data["checks"]), 8)
        self.assertTrue(
            all(
                len(note) == 113
                for row in data["switch"]["arrival_log"]
                for note in row
            )
        )

        def probe(key):
            return torch.tensor(data["predictions"][key], dtype=torch.float64)

        v = probe("conditional473")
        p = probe("switch")
        j = probe("pastonly_" + "c479")
        h = probe("held_" + "c479")
        self.assertTrue(
            torch.allclose(v, probe("zero_" + "c479"), rtol=0, atol=1.0e-10)
        )
        self.assertTrue(torch.allclose(p, probe("switch_check"), rtol=0, atol=1.0e-10))
        for i, line in enumerate(data["checks"]):
            first = line[0] + 1
            self.assertTrue(
                torch.allclose(
                    v[i, : first + 1], j[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )
            self.assertTrue(
                torch.allclose(
                    p[i, : first + 1], h[i, : first + 1], rtol=0, atol=1.0e-10
                )
            )
