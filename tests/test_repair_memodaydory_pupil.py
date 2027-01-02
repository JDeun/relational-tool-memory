import unittest

import rtm_repair_memodaydory_pupil as p
import torch


class PupilTests(unittest.TestCase):
    def test_tie(self):
        s = p.lock(
            {k: {"learned": 0.44, "never": 0.44} for k in ["quadratic", "bounded"]}
        )
        self.assertFalse(s["bounded"]["allow"])
        self.assertFalse(s["bounded"]["keep"])
        self.assertTrue(s["quadratic"]["keep"])

    def test_trade(self):
        s = p.lock(
            {
                "quadratic": {"learned": 0.51, "never": 0.5},
                "free": {"learned": 0.499, "never": 0.53},
            }
        )
        self.assertTrue(s["quadratic"]["allow"])
        self.assertTrue(s["free"]["keep"])
        self.assertFalse(s["free"]["allow"])

    def test_fee(self):
        x = p.n.tensor([[0], [1], [2]])
        w = p.n.tensor([[0.01], [p.d.COST]])
        self.assertEqual(p.mask(x, w).tolist(), [[False, True, True]])

    def test_unchanged(self):
        x = p.n.tensor([[0], [1], [2]])
        v = torch.zeros(1, 5, 4, dtype=p.g.DT)
        w = p.a.mass(p.n.tensor([1])).transpose(1, 2)
        z = p.net_gate(x, p.d.policy(v, "joint"), v, w, "joint")
        self.assertFalse(z.any())
