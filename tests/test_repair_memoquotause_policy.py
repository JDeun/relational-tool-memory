import unittest

import numpy as np
from rtm_repair_memoquotause_policy import report


class DesignTest(unittest.TestCase):
    def test_history_pairing(self):
        x = report()[1]
        flip = x["flip"]
        np.testing.assert_array_equal(flip[flip], np.arange(64))
        changed = (x["expected"] != x["expected"][flip]).any(-1)
        np.testing.assert_array_equal(changed, np.arange(64) % 4 >= 2)
        np.testing.assert_array_equal(x["expected"][2::4], x["expected"][3::4])
