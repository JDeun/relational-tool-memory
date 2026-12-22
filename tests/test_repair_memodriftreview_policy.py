import unittest

import numpy as np
from rtm_repair_memodriftreview_policy import capture, generate


class TestArchive(unittest.TestCase):
    def test_separation(self):
        d = {
            "keys": np.ones((768, 8), int),
            "transport": ["mcp"] * 768,
            "preferred": ["slate"] * 768,
        }
        calls = []

        def preview(t, s, p, m, l, q):
            self.assertEqual((t, s, p, l, q), ("mcp", "south", "slate", "slate", 7))
            calls.append(m)
            return m - 2

        initial, path, error, noise = env = generate(10)
        bits = (path >> np.array([1, 0, 1, 0])) & 1

        def selector(i, o, e):
            np.testing.assert_array_equal(i, initial)
            np.testing.assert_array_equal(o, noise ^ bits)
            np.testing.assert_array_equal(e, error)
            o[:] = -1
            return {}

        h = capture(d, env, preview, selector)
        self.assertEqual(len(calls), 4096)
        np.testing.assert_array_equal(h["archive"], bits ^ 1)
        np.testing.assert_array_equal(h["obs"], bits ^ noise)
        np.testing.assert_array_equal((error == 7 / 16).sum(1), 1)
