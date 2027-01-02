import unittest

import numpy as np
from rtm_repair_memolinkexpand_policy import measure, respond, world


class Sentinel(unittest.TestCase):
    def test_patterns(self):
        fake = {
            "keys": np.zeros((528, 8), int),
            "preferred": ["amber"] * 528,
            "transport": ["mcp"] * 528,
        }
        env = (
            np.ones((1, 8, 10), int),
            np.zeros((1, 8, 10), int),
            np.zeros((8, 2), int),
            np.arange(8),
        )

        def call(t, s, p, m, l, a):
            return m - 2

        _, _, truth = measure(fake, env, call)
        np.testing.assert_array_equal(truth[:, 2:] @ np.array([4, 2, 1]), np.arange(8))
        self.assertEqual(set(world()[3]), set(range(8)))

    def test_no_duplicates(self):
        def repeated(prob, ask):
            for stage in range(3):
                ask(stage, np.full((1, 14), 1, int))

        with self.assertRaises(ValueError):
            respond(np.full((1, 4), 0.25), np.zeros((1, 5), int), repeated)
