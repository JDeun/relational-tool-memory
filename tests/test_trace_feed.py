import unittest

import numpy as np
import rtm_trace_data as data
import rtm_trace_feed as feed


class TestLoggedMemory(unittest.TestCase):
    def test_mismatch(self):
        y, ok = feed.targets(np.array([[1, 0], [2, 2], [8, 0], [0, 0]]))
        np.testing.assert_allclose(y, [0, 2 / 3, 0, 0])
        np.testing.assert_array_equal(ok, [False, True, True, False])

    def test_change_does_not_go_back(self):
        keys = np.zeros((2, 24, 3), int)
        count = np.zeros((2, 24, 2), int)
        count[1, 3] = [2, 3]
        x = feed.encode(keys, count)
        np.testing.assert_array_equal(x[0, :4], x[1, :4])
        self.assertFalse(np.array_equal(x[0, 4, :36], x[1, 4, :36]))
        np.testing.assert_array_equal(x[0, 10, :36], x[1, 10, :36])
        self.assertFalse(np.array_equal(x[0, 10, 36:], x[1, 10, 36:]))
        count[0, 3] = [2, 3]
        a, b = feed.encode(keys, count)
        np.testing.assert_array_equal(a, b)

    def test_shared_history_uses_rejections(self):
        state = np.tile([0, 1, 2, 2, 2, 3, 0, 3], (3, 24, 1))
        family = np.arange(72).reshape(3, 24) % 4
        v = data.tools.table()
        out = data.history(v, state, family)
        np.testing.assert_array_equal(out["counts"][0, 0], [1, 3])
        np.testing.assert_array_equal(out["reject"][0, 0], [4, 3])
        v["status"][0, 2, 1] = 0
        with self.assertRaises(AssertionError):
            data.history(v, state, family)
