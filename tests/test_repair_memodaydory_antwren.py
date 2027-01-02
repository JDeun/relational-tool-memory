import unittest

import rtm_repair_memodaydory_antwren as r
import torch


class Plan(unittest.TestCase):
    def test_plan(self):
        lam = torch.tensor([0.2, -0.3, 0.0], dtype=r.D)
        w = r.initial(lam, torch.stack((lam, lam / 2), 1))
        self.assertEqual(w.shape, (3, 4, 2))

        def see(j):
            return torch.ones_like(j, dtype=r.D)

        for kind in ("greedy", "fixed", "planned"):
            left = r.run(w, r.RATES, see, kind)
            right = r.run(w, r.RATES, see, kind, True)
            self.assertTrue(torch.allclose(left[-1], right[-1]))
            self.assertTrue(torch.equal(left[0][0], right[0][0]))

    def test_shape(self):
        w = torch.full((2, 3, 4, 2), 0.5, dtype=r.D)
        self.assertTrue(torch.allclose(r.contract(w, True)[2], r.contract(w)[2]))
