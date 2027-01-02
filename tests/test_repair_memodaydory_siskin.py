import unittest

import rtm_repair_memodaydory_siskin as s
import torch


class Siskin(unittest.TestCase):
    def test_marginal(self):
        ans = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=s.r.DT)
        cond = torch.arange(24, dtype=s.r.DT).reshape(1, 3, 8)
        z = s.logits(ans, cond, "coherent").softmax(-1).reshape(1, 3, 2, 4)
        torch.testing.assert_close(z.sum(2), ans.softmax(-1)[:, None].expand(1, 3, 4))
        self.assertIs(s.logits(ans, cond, "trained"), cond)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            s.logits(None, None, "invalid")
