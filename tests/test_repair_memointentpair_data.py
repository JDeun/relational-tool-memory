import unittest

import numpy as np
import rtm_repair_memointentpair_data as p


class Cases(unittest.TestCase):
    def test_panel(self):
        _, d = p.report()
        v = p.public(d)
        self.assertFalse({"target", "match", "allowed"} & v.keys())
        self.assertEqual(len(set(v["query"][512:])), 128)
        self.assertEqual(len(set(v["cards"][512:].flat)), 64)
        rows = np.arange(512, 1536)
        a = 4 + 2 * d["match"][rows]
        keys = v["keys"]
        amount = 6 + (keys[rows, 0] ^ keys[rows, a] ^ keys[rows, a + 1])
        np.testing.assert_array_equal(
            amount.reshape(2, 32, 4, 2, 2),
            np.broadcast_to(d["target"][None, :, :, None, :], (2, 32, 4, 2, 2)),
        )
        np.testing.assert_array_equal(v["cards"][rows ^ 2], v["cards"][rows, ::-1])
        np.testing.assert_array_equal(v["query"][rows ^ 2], v["query"][rows])
        d["keys"][-1, 3] ^= 1
        with self.assertRaises(AssertionError):
            p.public(d)
