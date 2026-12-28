import unittest

import numpy as np
import rtm_repair_memodaydory_bluegoshawk as t


class Online(unittest.TestCase):
    def test_identity(self):
        u = t.v.vec(np.arange(24).reshape((1, 3, 8)))
        q = t.v.vec([np.arange(9).tolist()])
        p = None, u, q, None
        a = t.v.vec([1.0])
        b = t.apply(t.apply(p, a), a)
        self.assertTrue(t.torch.equal(u, b[1]) and t.torch.equal(q, b[2]))

    def test_no_lookahead(self):
        rng = np.random.default_rng(86112)
        data = [t.g.generate(rng, t.g.ENV[1])[0] for _ in range(6)]
        z = rng.random((6, 9, 4))
        k = np.ones(6, int)
        obs = np.zeros(6, bool)
        a = t.context(data, z, k, obs, t.g.RISK)[0]
        obs[-1] = True
        b = t.context(data, z, k, obs, t.g.RISK)[0]
        np.testing.assert_array_equal(a, b)
