import unittest

import numpy as np
import rtm_repair_memodaydory_coppermyna as r


class Joint(unittest.TestCase):
    def test_check(self):
        rng = np.random.default_rng(103199001)
        net, rho = r.train(rng)
        k = r.f.kernel(rho)
        v, g = r.draw(rng, 5, r.links(rng), 13)
        e = r.start(rng, v)
        p = rng.dirichlet(np.ones(22), 5)
        j = r.joint(net, k, e, g, p)
        np.testing.assert_allclose(j.sum((2, 3)), 1)
        q = r.b.e.posterior(net, e)[1]
        w = q[0][:, None] * (k[r.f.index(g)[0]] @ r.P.T)[r.d.U] * p[0]
        lik = r.b.t.possible(net, e)[0]
        ref = sum(lik[:, :, i, None] * w[i] for i in range(96)) / w.sum()
        np.testing.assert_allclose(j[0], ref)
        self.assertTrue(np.all(r.info(j) > -1e-12))
        np.testing.assert_allclose(
            r.evidence(net, k, e, g), r.evidence(net, k, e._replace(j=(e.j + 2) % 8), g)
        )

    def test_trial(self):
        self.assertLess(r.trial(103199002, 1)["error"], 1.0e-11)
