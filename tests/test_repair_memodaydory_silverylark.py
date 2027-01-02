import unittest

import numpy as np
import rtm_repair_memodaydory_silverylark as a
import torch


class Delta(unittest.TestCase):
    def test_end(self):
        rng = np.random.default_rng(120799001)
        _, _, base, _ = a.b.i.j.r.init(120799001)
        head = a.b.vec(rng.normal(size=(8, 6)))
        x = a.b.vec(rng.normal(size=(16, 8, 8)))
        cache = a.Prefix(base, head)
        for shared in (False, True):
            if shared:
                x[:, :7] = x[:1, :7].clone()
            y, _, _ = cache.end(x, True, False)
            self.assertTrue(torch.equal(y, (base.layer(x, 2)[:, -1] @ head).sign()))
