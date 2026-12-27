import unittest

import rtm_repair_memodaydory_woollyneck as w
import torch


class Causality(unittest.TestCase):
    def test_future(self):
        log = torch.tensor([[0, 1, 0]] * 64)
        z = torch.ones((128, 3), dtype=torch.long)
        a, m = w.rates(log, z)
        z[19:] = torch.tensor([5, 6, 7])
        b, d = w.rates(log, z)
        self.assertTrue(all(torch.equal(v[:20], b[k][:20]) for k, v in a.items()))
        self.assertFalse(m[0])
        self.assertTrue(m[-1])
        self.assertFalse(d[-1])

    def test_rows(self):
        z = torch.tensor([[1, 1, 1], [1, 1, 1]])
        q = w.h.priors(z, torch.tensor([[0.0], [1.0]]), 1.0)
        self.assertTrue(torch.allclose(q["joint"][0], q["independent"][0]))
        self.assertTrue(torch.allclose(q["joint"][1], q["first"][1]))
