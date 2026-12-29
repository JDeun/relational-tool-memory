import unittest

import numpy as np
import rtm_repair_memodaydory_greyforestchat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(199356001 + 50)
        for k in range(8):
            m.trial(199356001 + 100 * k, k, trained, 32)

    def test_pair(self):
        from types import SimpleNamespace

        v = SimpleNamespace(
            u=np.array([0.8, 0.45, 0.7, 0.8]),
            labels=np.tile(np.arange(5), (4, 1)),
            public=np.array([0, 2, 1, 4]),
        )
        z = np.broadcast_to(v.u[None, :, None] / 10.0, (2, 4, 5))
        S = np.tile(np.array([0.55, 0.16, 0.1, 0.09, 0.1]), (2, 5, 1))
        mass = m.expand(v, z, S, np.ones(4, bool))
        pub = m.g.public(v)
        for j in range(16):
            mask = (j >> np.arange(4)) % 2 == 1
            ref = m.legacy.guard(mass, np.where(mask, pub, -1), pub)[0]
            np.testing.assert_array_equal(m.conditional(v, z, S, mask), ref)
