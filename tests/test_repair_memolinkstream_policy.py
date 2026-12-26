import unittest

import numpy as np
import rtm_repair_memolinkstream_policy as p


class Policy(unittest.TestCase):
    def test_paired(self):
        a, b = [p.world(s, seed=88) for s in (True, False)]
        for x, y in zip(a[0][:-1], b[0][:-1], strict=True):
            np.testing.assert_array_equal(x, y)
        for k in (1, 2):
            np.testing.assert_array_equal(a[k], b[k])
        boundary = np.isin(np.arange(8192) % 256 // 64, [0, 3])
        np.testing.assert_array_equal(a[3][boundary], b[3][boundary])
        self.assertGreater((a[3] != b[3]).sum(), 0)

    def test_cannot_ask_for_both_first(self):
        def bad(prob, count, ask):
            ask(0, np.full((2, 5), 4))

        with self.assertRaises(ValueError):
            p.audit_choices(np.ones((2, 4)), np.zeros(2), np.zeros((2, 5)), bad)
