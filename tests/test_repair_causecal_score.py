import unittest

import numpy as np
import rtm_repair_causecal_score as s


class Score(unittest.TestCase):
    def test_reference_and_ends(self):
        m = np.full((2, 5, 5), 0.08)
        m[1] = 0.05
        fixed = (0.5 - s.p.GRID) ** 2
        np.testing.assert_array_equal(s.grade(m, fixed), True)
        m[0, 0, 0] = 0.25
        self.assertFalse(s.grade(m, fixed)[0])
        m[0, 0] = 0.05
        self.assertFalse(s.grade(m, fixed)[2])
