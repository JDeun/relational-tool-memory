import unittest

import numpy as np
from rtm_repair_memodrifttrust_policy import acquire, generate


class TestHidden(unittest.TestCase):
    def test_public_only(self):
        rng = np.random.default_rng(91)
        d = {
            "keys": rng.integers(2, size=(768, 8)),
            "preferred": np.repeat("amber", 768),
            "transport": np.repeat("openapi", 768),
        }
        env = generate(7)
        _, truth, reverse, flag, fault = env
        x, archive = acquire(d, env, lambda t, s, p, m, l, q: m == 3)
        self.assertEqual(set(x), {"initial", "obs", "flag", "review"})
        np.testing.assert_array_equal(reverse[0, :, :12], reverse[0, :, 12:])
        np.testing.assert_array_equal(reverse[1, :, :12], 1 - reverse[1, :, 12:])
        bit = (truth >> (1 - np.arange(24) % 2)) & 1
        self.assertEqual(archive.size, 6144)
        np.testing.assert_array_equal(x["obs"], bit ^ fault)
        np.testing.assert_array_equal(
            x["review"], np.where(np.arange(24) % 6 == 0, bit, -1)
        )
        np.testing.assert_array_equal(x["flag"], flag)
