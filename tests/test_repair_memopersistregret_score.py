import unittest

import numpy as np
import rtm_repair_memopersistregret_score as r


class Value(unittest.TestCase):
    def test_regret(self):
        p = r.p
        data = p.parent.parent.policy(
            {"cost": np.array([17, 70]) / 256, "rates": p.parent.parent.RATES}
        )
        x = p.policy(p.parent.policy(data))
        v = {"vote": np.zeros((2, 64, 2, 2, 2, 19))}
        y = r.evaluate(v, x)
        np.testing.assert_allclose(y["summary"], 0.5)
        np.testing.assert_allclose(
            y["excess"][[0, 2], 3], y["worst"][3], atol=1e-12, rtol=0
        )
        self.assertLessEqual(y["worst"][3], y["worst"][:3].min() + 1e-12)
        self.assertEqual(y["groups"].shape, (2, 16, 3, 4))
        with self.assertRaises(ValueError):
            r.evaluate(v, {"action": np.empty(0)})
