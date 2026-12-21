import unittest

import numpy as np
import rtm_repair_spancheck_score as s


class Score(unittest.TestCase):
    def test_zero_cell(self):
        equal = np.ones((2, 5, 128, 2), bool)
        equal[:, 0] = False
        x = np.zeros((2, 5, 128, 2, 2))
        q = np.zeros((*x.shape, 9))
        q[..., 7] = 0.5
        out = s.grade(np.zeros((5, 128)), {"equal": equal, "part": x, "u": q})
        self.assertTrue(out["passed"].all())
        np.testing.assert_array_equal(out["count"][:, 1], [0, 256, 256, 256, 256])
        np.testing.assert_array_equal(out["gap"], 0.25)
        equal[:] = False
        self.assertFalse(
            s.grade(np.zeros((5, 128)), {"equal": equal, "part": x, "u": q})[
                "passed"
            ].any()
        )
