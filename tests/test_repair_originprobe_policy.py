import unittest

import numpy as np
import rtm_repair_originprobe_policy as p


class Freeze(unittest.TestCase):
    def test_blind(self):
        d = p.io.load(p.src.DEST, p.PINS[7324])
        alpha = p.io.load(p.peer.old.orientation.fit.DEST, p.PINS[7126])["alpha"]
        f = p.inspect(d, alpha)
        for key in ("index", "query", "example", "cross"):
            d.pop(key)
        g = p.inspect(d, alpha)
        for key in g:
            np.testing.assert_array_equal(f[key], g[key])
        np.testing.assert_array_equal(f["state"][..., 1], f["state"][..., 6])
        self.assertEqual(f["state"].shape, (16, 4, 2, 2, 16, 8))
