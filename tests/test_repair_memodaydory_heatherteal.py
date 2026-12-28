import unittest

import numpy as np
import rtm_repair_memodaydory_heatherteal as h


class Trust(unittest.TestCase):
    def test_ratio(self):
        rng = np.random.default_rng(88399001)
        m, rho = h.f.train(rng)
        a, b = h.f.links(rng)[:2]
        r, g, _ = h.ledger(rng, a, b)
        old, new = h.rows(m, h.f.kernel(rho), r, g)
        self.assertTrue(np.allclose(old[:, 40], 1 / 16))
        self.assertTrue(np.allclose(new[:, 40], 1 / 16))
        self.assertTrue(np.allclose(h.change(new, 0), h.unit(new.prod(0))))

    def test_labels(self):
        for i, q in enumerate(h.f.R):
            self.assertEqual(int(h.one(q).argmax()), i)
