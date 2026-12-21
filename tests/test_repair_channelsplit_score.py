import unittest

import numpy as np
from rtm_repair_channelsplit_score import evaluate


class Ordering(unittest.TestCase):
    def test_single_block(self):
        i = np.array(list(np.ndindex(8, 2, 8)))
        i[:, 2] %= 2
        t = 1 - 2 * i[:, 2]
        subset = ((np.arange(32)[:, None] & 8) > 0) * t
        choice = np.stack([-t, t, t, -t])
        res = evaluate(choice, subset, np.ones(128, bool), i)
        np.testing.assert_array_equal(res["credit"], [0, 0, 0, 0.5, 0])
        np.testing.assert_array_equal(res["accepted"], [True, False, True])
        np.testing.assert_array_equal(res["cells"][0], [128, 128, -256])
