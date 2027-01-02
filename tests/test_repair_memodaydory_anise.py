import unittest

import rtm_repair_memodaydory_anise as a
import torch


class TestAnise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.r.a.t.setup()
        cls.stack = a.r.a.t.make(1763100)
        cls.p = a.r.parameters(123)

    def test_consistency(self):
        actions = torch.arange(6).repeat_interleave(2)
        signs = torch.arange(12) % 2
        z = torch.tensor([[-1.0, 1.0, 1.0, -1.0, 1.0]] * 12, dtype=a.DT)
        q = torch.full((12,), 0.125, dtype=a.DT)
        for mode in a.MODES:
            ans, joint, end = a.forward(
                self.stack, self.p, mode, (z, q, actions, signs)
            )
            torch.testing.assert_close(
                joint.exp().sum(2), ans.softmax(-1)[:, None].expand(-1, 6, -1)
            )
            if mode != "split":
                torch.testing.assert_close(
                    end.softmax(-1), joint[torch.arange(12), actions, signs].softmax(-1)
                )

    def test_uninformative_likelihood(self):
        p = [torch.zeros_like(t) for t in self.p]
        p[5] = torch.arange(4, dtype=a.DT)
        args = (
            torch.ones(1, 5, dtype=a.DT),
            torch.ones(1, dtype=a.DT) * 0.625,
            torch.tensor([4]),
            torch.tensor([1]),
        )
        now, _, end = a.forward(None, p, "direct", args)
        torch.testing.assert_close(now.softmax(-1), end.softmax(-1))
