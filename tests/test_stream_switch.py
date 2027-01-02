import unittest

import numpy as np
import rtm_carry_online_budget_stream_switch as study


class TestSwitch(unittest.TestCase):
    def test_reenable_and_no_future(self):
        log = np.zeros((2, 1, 1, 64))
        log[1, 0, 0, 7:12] = [-2, 2, 3, -1, 3]
        time = np.arange(7, 12)
        rows = np.zeros_like(time)
        steps = np.arange(8)[None]
        ix = rows, rows, time
        given = study.masks(log, steps, ix)
        np.testing.assert_array_equal(given[0], [0, 1, 1, 0, 1])
        np.testing.assert_array_equal(given[3], [0, 1, 0, 1, 1])
        log[..., 10:] *= -1
        for a, b in zip(given, study.masks(log, steps, ix), strict=True):
            np.testing.assert_array_equal(a[:3], b[:3])
        with self.assertRaises(ValueError):
            study.masks(log, steps, (rows, rows, time - 1))
