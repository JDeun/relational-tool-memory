import unittest

import numpy as np
import rtm_repair_memofieldrepeat_score as s
from test_repair_memofieldcheck_score import example


class Outcomes(unittest.TestCase):
    def test_consistency(self):
        m = example()
        m["margins"] = m["vote"].astype(float)
        z = s.p.policy(m)
        y = s.evaluate(m, z)
        np.testing.assert_allclose(
            y["overall"][0, 0, 0, 0, 2], [0.775, 0.55, 0.775, 0.55, 1]
        )
        np.testing.assert_allclose(y["groups"][..., 0, :], y["groups"][..., 3, :])
        z["accept"][..., 3] = 0
        with self.assertRaises(AssertionError):
            s.evaluate(m, z)

    def test_equal_policies(self):
        m = example()
        m["margins"] = m["vote"].astype(float)
        z = s.p.policy(m)
        z["accept"][..., 1] = z["accept"][..., 0]
        y = s.evaluate(m, z)
        np.testing.assert_array_equal(y["gain"], 0)
        np.testing.assert_array_equal(y["keep"], False)
