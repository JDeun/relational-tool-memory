import unittest

import numpy as np
import rtm_repair_memodaydory_plumvalleyrobin as s


class Sign(unittest.TestCase):
    def test_layout(self):
        for z in range(211156001, 211156005):
            p = sorted(
                (s.model.scenario(z + 100 * k, k), s.flipped(z + 100 * k, k))
                for k in range(8)
            )
            self.assertEqual(len(set(p)), 8)

    def test_means(self):
        z = 211156006
        R, F, M, _, ask, _ = s.device(z, 2)
        obs = s.model.acquire(z, R, F, M, ask, 0, "active")[0]
        old = (3, np.array([0, 41]))
        v = np.array([0.4, -0.1, -0.6, 0.025])
        for w in (0.0, 0.2, 0.5, 0.8, 1.0):
            a = s.evaluate(R, F, M, obs, old, v, False, w)
            b = s.evaluate(R, F, M, obs, old, -v, True, 1.0 - w)
            for j in [0, 2]:
                np.testing.assert_allclose(a[j], b[j], atol=2.0e-12, rtol=0.0)

    def test_undo(self):
        z = 211156007
        trained = s.core.a.c.fit(z + 50)
        for k in (1, 4, 6):
            row = s.trial(z + 100 * k, k, trained, s.core.sensor.learn(z), 48)
            self.assertEqual(len(row["info"]["unseen"]), 60)
            self.assertEqual(row["info"]["edits"][-4:-2], [0, 0])
