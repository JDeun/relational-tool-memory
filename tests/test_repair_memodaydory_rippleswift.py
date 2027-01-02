import unittest

import numpy as np
import rtm_repair_memodaydory_rippleswift as t
import torch


class Signed(unittest.TestCase):
    def test_inverse(self):
        y = np.repeat(t.o.BITS[:, None, :], 3, axis=1)
        e = np.array([0.11, 0.19, 0.08, 0.2])
        q = t.signed(y, e)
        np.testing.assert_allclose(q.sum(1), 1.0)
        self.assertLess(q.min(), 0)
        m = t.o.tables([(1.0, np.ones(16) / 16, e)])[0]
        np.testing.assert_allclose(16 * m.T @ q, np.eye(16), atol=1e-12)

    def test_train(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(591)
        data, scale = t.dataset(rng, 5)
        bundle, _ = t.setup(760, rng, data, 2)
        self.assertIn("middle", t.p.test(rng, bundle, scale, 16, 0, 1))
