import unittest

import numpy as np
import rtm_repair_memodaydory_nutmegkite as m
import torch


class Features(unittest.TestCase):
    def test_causal(self):
        d, key = m.t.panel(np.random.default_rng(88115), 1, 12)
        x, r = m.features(d)
        u, q = m.features(m.t.extra(d, key[0]))
        self.assertTrue(torch.equal(r, q))
        self.assertTrue(torch.equal(x[:, :6], u[:, :6]))
        self.assertEqual(int(x[:, 6].abs().sum()), 0)
        self.assertEqual(int(u[:, 6, 6].sum()), 12)

    def test_order(self):
        d, _key = m.t.panel(np.random.default_rng(88117), 1, 12)
        x, _r = m.features(d)
        p = (
            [torch.eye(8, dtype=x.dtype)] * 4
            + [torch.zeros(8, dtype=x.dtype)]
            + [None] * 3
        )
        self.assertTrue(torch.allclose(m.cell(x, p, True), m.cell(x.flip(1), p, True)))
        self.assertFalse(
            torch.allclose(m.cell(x, p, False), m.cell(x.flip(1), p, False))
        )
