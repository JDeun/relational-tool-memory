import unittest

import numpy as np
import rtm_repair_memofieldaudit_score as s
from test_repair_memofieldcheck_score import example


class Noisy(unittest.TestCase):
    def test_perfect(self):
        m = example()
        m["margins"] = m["vote"].astype(float)
        out = s.evaluate(m, s.p.policy(m))["overall"]
        np.testing.assert_allclose(out[0, 0, 0, 0, 1], [0.775, 0.55, 0.775, 0.55, 1])
        np.testing.assert_allclose(out[0, 0, 0, 0, 3], [1, 1, 1, 1, 0])
        np.testing.assert_allclose(out[0, 1, 0, 0, 1], [0.65, 0.4125, 0.65, 0.4125, 1])

    def test_uninformative(self):
        m = example()
        m["margins"] = m["vote"].astype(float)
        m["output"][:] = 0
        y = s.evaluate(m, s.p.policy(m))
        np.testing.assert_allclose(y["groups"][..., 2], 0.5)
        np.testing.assert_allclose(y["groups"][..., 3], 0.25)
