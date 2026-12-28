import unittest

import numpy as np
import rtm_repair_memodaydory_copperfinch as t
import torch


class Future(unittest.TestCase):
    def test_marginal(self):
        old, now, _, _ = t.r.make(np.random.default_rng(684))
        _, parts, _ = t.representation(old, now)
        c = t.repeat(old, now, parts)
        np.testing.assert_allclose(c.sum(1), 1)
        for i, (m, z) in enumerate(parts):
            np.testing.assert_allclose(
                c[:, :, i] @ t.o.BITS, z[:, :, 1, :].sum(2) / m.sum(1, keepdims=True)
            )

    def test_pair(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(852)
        data, scale = t.dataset(rng, 8)
        bundle, _ = t.setup(174, rng, data, 2)
        self.assertIn("early", t.test(rng, bundle, scale, 16, 1, 1))
