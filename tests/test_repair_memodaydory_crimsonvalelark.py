import unittest

import numpy as np
import rtm_repair_memodaydory_crimsonvalelark as b


class Anchor(unittest.TestCase):
    def test_ties(self):
        z = np.arange(4.0)[:, None] * np.ones((4, 4))
        self.assertEqual(b.select(z, z[:, 0])[0], 0)
        z[:, 0] = -2
        z[:, 2] += 1
        t = b.select(z, z[:, 1] + 0.125)
        self.assertEqual(t[:2], (1, 0.125))
        np.testing.assert_array_equal(b.mix(z, t), z[:, 1] + 0.125)

    def test_same(self):
        s = 215156001
        R, F, M, _, ask, _ = b.agent.device(s, 0)
        obs = b.net.observations(s, R, ask)[0]
        state = b.net.prior(s, 0)
        out, _, _, z, p, grid = b.forecast(R, F, M, obs, state)
        q, short = b.fold(R, F, M, obs, state, np.arange(288, 384), True)
        last = b.select(q, obs[2][288:])
        cv = b.select(p, obs[2])
        for x, y in [
            (out[0][0], b.mix(z, cv)),
            (out[1][0], b.mix(short, last)),
            (grid[:, 0], b.mix(z, last)),
            (grid[:, 1], b.mix(short, cv)),
        ]:
            np.testing.assert_allclose(x, y, rtol=0, atol=2e-12)

    def test_repair(self):
        s = 215156002
        v = b.trial(
            s, 0, b.net.core.a.c.fit(s + 50), b.net.core.sensor.learn(s), b.train(s), 64
        )
        self.assertEqual(v["scores"]["protected"], v["scores"]["checked"])
        self.assertEqual(v["scores"]["undo"], v["scores"]["dirty"])
        self.assertEqual(len(v["info"]["unseen"]), 112)
