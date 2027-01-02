import unittest

import numpy as np
import rtm_repair_memorepeatcap_score as s
from test_repair_memorepeat_score import sample


class BoundTest(unittest.TestCase):
    def test_constant(self):
        z = s.p.policy(sample())
        z["votes"][:] = 1
        y = s.evaluate(z)
        np.testing.assert_allclose(y["cap"], 0.5)
        np.testing.assert_allclose(y["shared"], 0)
        self.assertTrue(y["excluded"].all())

    def test_past_only(self):
        z = s.p.policy(sample())
        z["votes"][:] = np.array([1, -1])[:, None]
        y = s.evaluate(z)
        np.testing.assert_allclose(y["cap"][:, 0], 1)
        self.assertTrue((y["known"][:, 1, 0] > y["cap"][:, 1, 0]).all())
        np.testing.assert_allclose(y["shared"], 0)

    def test_skip_helps(self):
        # With both records identical, a noisy repeat may be detrimental.
        z = s.p.policy(sample())
        z["votes"][:] = np.array([[1, 0], [0, -1]])
        y = s.evaluate(z)
        self.assertTrue((y["cap"][:, 1, 1] > y["cap"][:, 1, 0]).all())
        np.testing.assert_allclose(y["cap"][:, 0, 0], 1 - z["rates"].mean() / 2)
