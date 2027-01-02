import unittest

import numpy as np
import rtm_repair_memodaydory_snowydove as a
import torch


class Projection(unittest.TestCase):
    def test_both(self):
        rng = np.random.default_rng(117799001)
        _, _, base, _ = a.b.i.j.r.init(117799002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        maps = a.layout(base, head)
        x = a.b.vec(rng.normal(size=(16, 8, 8)))
        logits = x[:, -1] @ head
        ref = base.layer(x, 2)[:, -1] @ head
        c, test = a.costs(base, x, logits, maps)
        torch.testing.assert_close(test, ref, rtol=0, atol=1.0e-12)
        for order in (torch.ones(16, dtype=torch.long), torch.arange(16) % 2):
            y, t = a.route(base, x, logits, maps, order)
            self.assertTrue(torch.equal(y, ref.sign()))
            self.assertEqual(t, int(c[torch.arange(16), order].sum()))
