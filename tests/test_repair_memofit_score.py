import unittest

import numpy as np
import rtm_repair_memofit_score as s
import rtm_repair_memofit_verify as independent
from rtm_repair_memofit_verify import verify
from test_repair_memofit_policy import panel


class EvaluationTest(unittest.TestCase):
    def test_independent(self):
        d, r = panel()
        z = s.p.policy(d, r)
        result = s.evaluate(z)
        verify(d, r, z, result)
        independent.statistics(z, result)
        self.assertEqual(result["passed"].shape, (2, 11))
        np.testing.assert_allclose(result["usage"].sum(-1), 1)

    def test_old_record(self):
        x = np.zeros((2, 32, 8, 2, 2, 81, 1), np.int8)
        for a in (0, 1):
            x[:, :, :, a] = 1 - 2 * a
        y, bad = s.integrate(x)
        np.testing.assert_allclose(s.aggregate(y), 0.81)
        np.testing.assert_allclose(s.aggregate(bad), 0.165)

    def test_slip(self):
        x = np.zeros((2, 32, 16, 2, 2, 81, 1), np.int8)
        x[:, :, ::2] = 1
        x[:, :, 1::2] = -1
        np.testing.assert_allclose(s.aggregate(s.integrate(x, True)[0]), 0.75)
        np.testing.assert_allclose(s.aggregate(s.integrate(x)[0]), 0.5)

    def test_no_change(self):
        z = s.p.policy(*panel())
        z["actions"].fill(0)
        z["weighted"].fill(0)
        y = s.evaluate(z)
        np.testing.assert_array_equal(y["mix"], 0.5)
        np.testing.assert_allclose(y["clean"], 0.5)
        self.assertFalse(y["passed"].any())
