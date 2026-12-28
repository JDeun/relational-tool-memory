import unittest

import numpy as np
import rtm_repair_memodaydory_wildredpoll as a
import torch


class Posterior(unittest.TestCase):
    def test_read(self):
        rng = np.random.default_rng(119199001)
        _, _, base, _ = a.b.i.j.r.init(119199002)
        head = a.b.vec(rng.normal(size=(8, 6)))
        x = a.b.vec(rng.normal(size=(16, 8, 8)))
        s, q, u = a.project(base, x, a.last.compile_maps(base, head))
        w = rng.dirichlet(np.ones(16), 16)
        v = rng.dirichlet(np.ones(96), 16)
        cell, p, mass = a.init(s, q, w, v)
        np.testing.assert_allclose(p, a.direct(v, w))
        v2 = rng.dirichlet(np.ones(96), 16)
        two, _ = cell.update(v2, w, mass)
        np.testing.assert_allclose(two, a.direct(v2, w))
        torch.testing.assert_close(
            a.read(base, x, u, q, cell), base.layer(x, 2)[:, -1], atol=1.0e-12, rtol=0
        )
