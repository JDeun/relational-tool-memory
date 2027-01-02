import unittest

import numpy as np
import rtm_repair_guardedit_score as s


class Guard(unittest.TestCase):
    def test_adoption(self):
        mean = np.full((5, 5, 2, 3, 68), 0.6)
        mean[:, :, :, 2, 46] = 0.63
        risk = np.zeros((5, 5, 3))
        risk[0] = [0.16, 0.16, 0.165]
        risk[1] = [0.08, 0.06, 0.04]
        r = s.compare(mean, risk, np.ones(2, bool))
        np.testing.assert_array_equal(r["both"], [False, True])
        risk[1, :, 2] += 0.00001
        self.assertFalse(s.compare(mean, risk, np.ones(2, bool))["safer"])
        with self.assertRaises(ValueError):
            s.compare(mean, risk[:4], np.ones(2, bool))
