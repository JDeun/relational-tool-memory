import unittest

import numpy as np
import rtm_repair_memodaydory_dunecliffswift as e


class Ports(unittest.TestCase):
    def test_match(self):
        for s in range(209756001, 209756005):
            _R, F, M, P, ask, _ = e.original(s, 3)
            _R1, G, N, Q, port, _ = e.reroute(s, 3)
            p, q = e.mapping(s, 3)
            np.testing.assert_array_equal(F, G[..., q])
            np.testing.assert_array_equal(M, N[:, p])
            np.testing.assert_array_equal(P, Q)
            ix = np.arange(len(M))
            np.testing.assert_array_equal(
                ask(F.reshape(-1, 6), ix), port(G.reshape(-1, 6), ix)
            )

    def test_four(self):
        v = e.beliefs((3, np.array([10, 22])))
        self.assertTrue((v > 0.0).all())
        np.testing.assert_allclose(v.sum(1), 1.0)
        for s in range(209756006, 209756010):
            row = e.trial(s, 0, e.core.a.c.fit(s + 50), e.core.sensor.learn(s), 60)
            self.assertEqual(len(row["info"]["unseen"]), 44)
            self.assertEqual(row["info"]["vsfixedhist"][:2], [384, 384])
