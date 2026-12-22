import unittest

import numpy as np
import rtm_repair_keycluster_verify as v


class Exact(unittest.TestCase):
    def test_equal(self):
        for d in [np.zeros(32, int), np.arange(32) - 16, np.ones(32, int)]:
            self.assertEqual(v.count(d), v.s.tail(d))

    def test_rebuild(self):
        route = np.column_stack(
            [np.array(list(np.ndindex(40, 2, 2, 2))), np.zeros(320, int)]
        )
        rng = np.random.default_rng(7407)
        z = {
            **v.p.design(route),
            "votes": rng.integers(-1, 2, (2, 160, 2, 9), dtype=np.int8),
            "passed": np.array([True, False]),
        }
        v.compare(v.rebuild(z), v.s.evaluate(route, z))
