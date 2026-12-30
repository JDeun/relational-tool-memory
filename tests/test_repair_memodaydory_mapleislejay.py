import unittest

import numpy as np
import rtm_repair_memodaydory_hazelcliffswift as rot
import rtm_repair_memodaydory_mapleislejay as a


class Matched(unittest.TestCase):
    def test_balanced(self):
        counts = np.zeros((4, 4), int)
        for s in range(210956001, 210956005):
            rr = [a.scenario(s + 100 * k, k) for k in range(8)]
            self.assertEqual(sorted(rr), [0, 0, 1, 1, 2, 2, 3, 3])
            for k, t in enumerate(rr):
                counts[t, (s - 1 + k) % 4] += 1
        np.testing.assert_array_equal(counts, np.full((4, 4), 2))

    def test_transform(self):
        s = 210956009
        R, _F, M, _, ask, _ = a.device(s, 3)
        obs = rot.study0.observations(s, R, ask)[0]
        h = a.gate.Features(R, M, obs, True)
        for tag in [1, 6]:
            old = tag, np.array([0, 41])
            ids, _p = a.hypotheses(old)
            X = h.mat[:, ids].transpose(1, 0, 2)
            for u, v in zip(a.solve(h, ids), rot.marginal(X, obs[2]), strict=True):
                np.testing.assert_allclose(u, v, rtol=0.0, atol=2e-12)
            self.assertEqual(
                np.count_nonzero(a.posterior(h, old, stay=True)[1][:48]), 1
            )

    def test_end(self):
        s = 210956011
        coef = a.core.a.c.fit(s + 50)
        for k in (0, 1, 4, 7):
            row = a.trial(s + 100 * k, k, coef, a.core.sensor.learn(s), 48)
            self.assertEqual(len(row["info"]["unseen"]), 40)
            self.assertEqual(row["scores"]["directfit"], row["scores"]["protected"])
