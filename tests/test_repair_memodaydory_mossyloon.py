import unittest

import numpy as np
import rtm_repair_memodaydory_mossyloon as m


class Future(unittest.TestCase):
    def test_bridge(self):
        rng = np.random.default_rng(111399001)
        s = rng.dirichlet(np.ones(35 * 35)).reshape(35, 35)
        v = rng.uniform(0.5, 1.5, 35)
        expected = s * v
        actual = m.forecast((s.sum(0) * v)[None], s, 0.2, 0.3)
        np.testing.assert_allclose(
            actual[0],
            m.g.before.predict(expected, 0.2, 0.3, m.g.before.FAMILY).sum(0),
            atol=1e-12,
        )

    def test_probe(self):
        rng = np.random.default_rng(111399002)
        net, rho = m.g.train(rng)
        k, w = m.g.f.kernel(rho), m.g.links(rng)
        p = {"pair": (0.25, 0.5), "eps": 0.08}
        ref = m.reference(net, k, w, 0.08, rng)
        row = m.branch(net, k, w, rng, np.eye(35) / 35, p, ref, 3, 0)
        self.assertEqual(np.shape(row), (3, 9))
        self.assertEqual(row[1][-1], 0)
