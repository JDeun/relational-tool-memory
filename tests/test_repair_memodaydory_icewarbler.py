import unittest

import numpy as np
import rtm_repair_memodaydory_icewarbler as r


class Delay(unittest.TestCase):
    def test_mask(self):
        rng = np.random.default_rng(100799001)
        w, p = rng.dirichlet(np.ones(81), 2)
        first, joint = rng.uniform(0.03, 0.95, (2, 16, 81))
        for lag in (0, 4, 16):
            ref = r.eligible(w, p, first, joint, lag)
            for i in range(16):
                f, j = first.copy(), joint.copy()
                f[i:] = 1
                j[max(0, i - lag) :] = 1
                np.testing.assert_array_equal(
                    ref[: i + 1], r.eligible(w, p, f, j, lag)[: i + 1]
                )
                rows = np.concatenate(
                    (joint[: max(0, i - lag)], first[max(0, i - lag) : i])
                )
                v = 0.75 * w + 0.25 * p
                for row in rows:
                    v = r.f.prob.unit(v * row)
                np.testing.assert_allclose(v, ref[i], atol=1e-13, rtol=0)

    def test_replay(self):
        rng = np.random.default_rng(100799002)
        _, _, base, _ = r.f.b.i.j.r.init(100799003)
        x, _ = r.f.l.extended(rng, r.f.c.drawsign(rng, (16, 4)), 8)
        net, rho = r.f.train(rng)
        D = r.f.b.vec(rng.normal(size=(x.shape[-1], 4)))
        system = (base, D, D, net, rho, r.f.f.kernel(rho), r.f.links(rng))
        params = {
            "memory": [1.0, 1.0, 0.7],
            "simple": [1.0, 0.5, 0.0],
            "tab": 0.75,
            "adapter": 1.0,
        }
        r.amend(system, rng, params)
