import unittest

import numpy as np
import rtm_repair_conflictaudit_score as s


class Transfer(unittest.TestCase):
    def test_symmetric(self):
        h = np.zeros((2, 3))
        h[:, 1] = 1
        h[:, 2] = 0.5
        np.testing.assert_allclose(
            s.keep_quality(h, s.p.RATES), [[0.65, 0.95, 0.8], [0.95, 0.65, 0.8]]
        )

    def test_agreement(self):
        d = s.p.law()
        d.update(actions=s.p.decide(d), rates=s.p.RATES)
        d["actions"].fill(0.5)
        y = s.evaluate(d, np.ones((2, 32, 6)), np.ones(2, bool))
        np.testing.assert_allclose(y["rule"], 0.8)
        np.testing.assert_allclose(y["api"], 0.8)
        self.assertFalse(y["direct"])
        self.assertFalse(y["transfer"].any())

    def test_weak_binding(self):
        d = s.p.law()
        d.update(actions=s.p.decide(d), rates=s.p.RATES)
        d["actions"].fill(0)
        y = s.evaluate(d, np.full((2, 32, 6), 0.5), np.ones(2, bool))
        self.assertFalse(y["transfer"].any())
        np.testing.assert_allclose(y["end"], 0.5)

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, np.zeros((32, 6)), None)
