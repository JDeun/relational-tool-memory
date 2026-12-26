import unittest

import numpy as np
from rtm_repair_memodriftprobe_policy import acquire, generate


class TestProbeTrace(unittest.TestCase):
    def test_probes(self):
        d = {
            "keys": np.zeros((768, 8), int),
            "transport": np.repeat("mcp", 768),
            "preferred": np.repeat("amber", 768),
        }
        d["keys"][:, 4] = 1
        initial, state, cause, noise = generate(910)
        calls = []

        def check(t, s, p, mode, l, q):
            self.assertEqual((t, s, p, l, q), ("mcp", "south", "amber", "amber", 7))
            calls.append(mode)
            return mode == 3

        x = acquire(d, (initial, state, cause, noise), check)
        self.assertEqual(len(calls), 6144)
        np.testing.assert_array_equal(
            x["receipts"], np.array(calls).reshape(2, 24, 128).transpose(0, 2, 1) - 2
        )
        for j in (0, 1):
            chosen = x["choice"][j]
            actual = (state >> (1 - chosen)) & 1
            corruption = np.take_along_axis(noise, chosen[..., None], -1)[..., 0]
            np.testing.assert_array_equal(x["obs"][j], actual ^ corruption)
        altered = acquire(d, (initial, state, cause, 1 - noise), check)
        np.testing.assert_array_equal(altered["obs"][0], 1 - x["obs"][0])
        np.testing.assert_array_equal(altered["receipts"][0], x["receipts"][0])
