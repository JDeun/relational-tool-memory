import unittest

import numpy as np
import rtm_repair_memopairwrite_data as p


class Cases(unittest.TestCase):
    def test_cases(self):
        _, d = p.report()
        v = p.public(d)
        self.assertFalse({"match", "allowed", "target"} & v.keys())
        self.assertEqual(len(set(d["query"])), 192)
        self.assertFalse(set(d["cards"][:512].ravel()) & set(d["cards"][512:].ravel()))
        k = v["keys"]
        r = np.arange(len(k))
        which = 4 + d["match"] * 2
        q = 6 + (k[:, 0] ^ k[r, which] ^ k[r, which + 1])
        np.testing.assert_array_equal(q[:512], v["train"])
        np.testing.assert_array_equal(
            q[512:].reshape(2, 32, 4, 2, 2),
            np.broadcast_to(d["target"][None, :, :, None, :], (2, 32, 4, 2, 2)),
        )
        np.testing.assert_array_equal(d["match"][r ^ 1], 1 - d["match"])
        np.testing.assert_array_equal(k[r ^ 1], k)
        np.testing.assert_array_equal(d["cards"][r ^ 2], d["cards"][:, ::-1])
        np.testing.assert_array_equal((d["target"] == 7).sum(1), 2)
        d["steps"][0, 0] = 512
        with self.assertRaises(ValueError):
            p.public(d)
