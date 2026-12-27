import unittest

import rtm_repair_memodaydory_leaflove as r
import torch


class Skip(unittest.TestCase):
    def test_tail(self):
        w = r.q.initial(
            torch.ones(3, dtype=r.D),
            torch.tensor([[0.0, 0.0], [0.8, 0.5], [0.2, -0.2]], dtype=r.D),
        )
        k = torch.ones(3, dtype=torch.long)
        self.assertEqual(r.check(w, r.q.RATES, k).tolist(), [False, True, False])
        m = r.conditional(
            w,
            r.q.RATES,
            k,
            torch.zeros_like(k, dtype=torch.bool),
            torch.empty(0, dtype=r.D),
        )
        self.assertTrue(torch.allclose(m, torch.tensor([0.0, 0.8, 0.2], dtype=r.D)))
