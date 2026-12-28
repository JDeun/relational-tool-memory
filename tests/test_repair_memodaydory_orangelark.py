import unittest

import numpy as np
import rtm_repair_memodaydory_orangelark as r


class Choices(unittest.TestCase):
    def test_laws(self):
        rng = np.random.default_rng(104999001)
        w = r.links(rng)
        self.assertEqual(w.shape, (25, 32, 4))
        self.assertEqual([len(np.unique(row, axis=0)) for row in w[-3:]], [16, 16, 4])
        p = rng.dirichlet(np.ones(22), 64)
        obs = r.c.drawsign(rng, (64, 4))
        a = r.signed(p, 0.83, obs)
        np.testing.assert_allclose(
            r.tab(a, 1), r.fit.t.tables(r.f.kernel(0.83), p @ r.P, obs), atol=1e-13
        )

    def test_path(self):
        self.assertEqual(len(r.trial(104999002)), 12)
