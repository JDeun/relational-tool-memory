import unittest

import numpy as np
import rtm_repair_memodaydory_paleharrier as f
import torch


class Relation(unittest.TestCase):
    def test_signed(self):
        x, y = f.queries(np.random.default_rng(86799001), 50)
        self.assertTrue(torch.equal(x[:, -1, :6].sign(), y))

    def test_weak(self):
        rng = np.random.default_rng(86799002)
        m = f.p.train(rng)
        s = f.d.posterior(m, f.p.draw(rng, 18).dev.history)
        np.testing.assert_allclose(f.more(m, s, np.zeros((18, 4))), s)
