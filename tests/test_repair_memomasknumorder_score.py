import unittest

import numpy as np
import rtm_repair_memomasknumorder_score as s


class Tests(unittest.TestCase):
    def test_last(self):
        v = np.zeros((2, 64, 2, 2, 2, 19))
        v[:, :, :, :, 0] = 1
        v[:, :, :, :, 1] = -1
        x = s.p.policy(s.p.previous.policy())
        y = s.evaluate({"vote": v}, x)
        np.testing.assert_allclose(
            y["groups"][0, 0, :, :, 0, 1], np.broadcast_to(1 - x["error"], (5, 4))
        )
        np.testing.assert_allclose(
            y["groups"][1, 0, :, :, 0, 2],
            np.broadcast_to(1 - x["rates"][:, 1:], (5, 4)),
        )
        self.assertFalse(y["superior"].any())
        self.assertEqual(y["againstDirect"].shape, (2, 14))
        np.testing.assert_allclose(y["byError"][:, 0, :, 6], y["byError"][:, 3, :, 6])
        np.testing.assert_allclose(y["acceptance"][:, :, 6], 0)

    def test_bad(self):
        with self.assertRaises(ValueError):
            s.outcomes(np.zeros(1), {})
