import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_penalized as m


class CertificateTest(unittest.TestCase):
    def test_audit(self):
        base = np.array([[1.0, 1.0]])
        groups = np.broadcast_to(np.array([[1.0, -0.2]]), (40, 1, 2))
        den = np.arange(40) + 500
        x, cert = m.fit.minimize(base, groups * (m.fit.DEN / den[:, None, None]))
        gap, _ = m.certificate(base, groups, den, x, cert)
        self.assertLessEqual(gap, 1e-10)
        with self.assertRaises(ValueError):
            m.certificate(base, groups, den, x + 1.0, cert)
        cert["weights"][0] = -0.01
        with self.assertRaises(ValueError):
            m.certificate(base, groups, den, x, cert)

    def test_training_is_separate(self):
        self.assertIs(m.prev.Study.action, m.stats.Training.action)
        self.assertIs(m.prev.Study.predictions, m.stats.Training.predictions)
