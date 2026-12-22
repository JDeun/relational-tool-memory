import unittest

import numpy as np
from rtm_repair_memooriginuse_verify import review


class Original(unittest.TestCase):
    def test_choice(self):
        x = np.array(
            [[[[0.51, 0.49, 0, 0], [0.4, 0.1, 0.4, 0.1], [0.25, 0.25, 0.25, 0.25]]]]
        )
        c, b, q = review(x, np.array([[[1, 1]]]))
        np.testing.assert_array_equal(c, [[[1, 0, 0]]])
        np.testing.assert_array_equal(b, 1)
        np.testing.assert_array_equal(q, [[[1, 2, 2]]])
