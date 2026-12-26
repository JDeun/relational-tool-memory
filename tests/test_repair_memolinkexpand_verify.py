import unittest

import numpy as np
from rtm_repair_memolinkexpand_verify import target


class Tables(unittest.TestCase):
    def test_rules(self):
        s = np.arange(4)
        for i, expected in [
            (5, s),
            (3, [0, 2, 1, 3]),
            (6, [0, 3, 3, 0]),
            (1, [0, 0, 0, 3]),
        ]:
            np.testing.assert_array_equal(target(s, np.full(4, i)), expected)
