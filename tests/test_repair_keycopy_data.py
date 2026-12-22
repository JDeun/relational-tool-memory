import unittest

import numpy as np
import rtm_repair_keycopy_data as p


class Key(unittest.TestCase):
    def test_blind(self):
        d = p.io.load(p.prior.DEST, p.PINS[7369])
        k = p.prepare({x: d[x] for x in ("index", "mass", "general")})
        self.assertEqual(k["route"].shape, (320, 5))
        np.testing.assert_array_equal(np.sort(k["route"][64::2, 4]), np.arange(128))
        np.testing.assert_array_equal(k["key"], (d["truth"] < 0).astype(int))
        d["mass"][[3, 6]] = d["mass"][[6, 3]]
        flipped = p.prepare(d)
        np.testing.assert_array_equal(k["key"], 1 - flipped["key"])
        np.testing.assert_array_equal(k["route"], flipped["route"])
        d["mass"][3] = d["mass"][0]
        with self.assertRaises(ValueError):
            p.prepare(d)
