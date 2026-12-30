import unittest

import numpy as np
import rtm_repair_memodaydory_glassfirauk as b


class Folds(unittest.TestCase):
    def test_blind(self):
        s = 214156001
        state = b.net.prior(s, 0)
        R, F, M, _, ask, _ = b.agent.device(s, 0)
        obs = b.net.observations(s, R, ask)[0]
        idx = np.arange(96, 192)
        base = b.fold(R, F, M, obs, state, idx, False)
        obs[2][idx] = 1
        check = b.fold(R, F, M, obs, state, idx, False)
        np.testing.assert_array_equal(base[0], check[0])

    def test_matches(self):
        s = 214156003
        p = b.train(s)
        for k in (0, 3):
            v = b.trial(
                s + 100 * k,
                k,
                b.net.core.a.c.fit(s + 50),
                b.net.core.sensor.learn(s),
                p,
                48,
            )
            self.assertEqual(v["scores"]["protected"], v["scores"]["checked"])
            self.assertEqual(v["scores"]["undo"], v["scores"]["dirty"])
            self.assertEqual(len(v["info"]["unseen"]), 84)

    def test_rate(self):
        a = np.zeros(96)
        self.assertEqual(
            b.choose(a, np.column_stack([a + 1, a - 1, a]), a + 0.25)[:2], (1, 0.25)
        )
