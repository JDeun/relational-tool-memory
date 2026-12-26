import unittest

import numpy as np
import rtm_repair_memoallocation_score as s


class PairedAudit(unittest.TestCase):
    def test_all(self):
        v = np.tile(s.target()[None, :, :, None], (2, 1, 1, 36))
        y = s.evaluate(s.p.policy(v), v)
        np.testing.assert_array_equal(
            y["overall"][0, 0], [0.75, 0.875, 0.875, 0.875, 1]
        )
        np.testing.assert_array_equal(y["adjusted"], 1)

    def test_benefit(self):
        v = np.tile(s.target()[None, :, :, None], (2, 1, 1, 36))
        v.reshape(2, 4, 16, 4, 16, 36)[:, :, :, 2:] = 0
        y = s.evaluate(s.p.policy(v), v)
        self.assertTrue(y["keep"].all())
        self.assertFalse(y["superior"].any())
        self.assertAlmostEqual(y["overall"][1, 0, 2] - y["overall"][1, 0, 1], 0.125 / 3)

    def test_partial(self):
        with self.assertRaises(ValueError):
            s.evaluate({}, np.zeros((2, 4, 1024, 4)))
