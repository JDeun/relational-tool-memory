import unittest

import numpy as np
import rtm_repair_keyuse_score as s


class Score(unittest.TestCase):
    def test_control(self):
        g = np.full((2, 32, 2, 5), 0.5)
        g[..., 3] = 0.6
        self.assertTrue(s.gates(g, np.ones(2, bool))["internal"].all())
        g[0, :, 1, 3] = 0.5
        g[1, :, :, 1] = 0.6
        y = s.gates(g, np.ones(2, bool))
        np.testing.assert_array_equal(y["used"], [False, True])
        self.assertFalse(y["internal"].any())

    def test_perfect(self):
        d, _ = s.p.guard.old.inputs()
        route = s.io.load(s.src.DEST, s.PINS[7390])["route"]
        f = s.io.load(s.p.guard.DEST, s.PINS[7384])
        key = s.p.route_keys(f, (d["truth"] < 0).astype(int))
        t = (1 - 2 * route[64::2, 2, None]) * np.array([1, -1])
        v = np.broadcast_to(t[None, :, :, None], (2, 128, 2, 5))
        e = s.end_to_end(route, d["truth"], v, key, f["allow"][:, 1])
        env = s.p.guard.environments()
        a, b, err = env.T
        np.testing.assert_allclose(
            e[0, :, 0, 1, 2], a + (1 - a - b) * (1 - err), atol=1e-12, rtol=0
        )
