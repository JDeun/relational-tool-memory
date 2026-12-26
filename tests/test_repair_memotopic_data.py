import unittest

import numpy as np
import rtm_repair_memotopic_data as p


class Exposure(unittest.TestCase):
    def test_cycles(self):
        s, t = p.schedule()
        for a in range(0, 128, 32):
            for j in (0, 1):
                np.testing.assert_array_equal(
                    np.sort(s[a + j : a + 32 : 2].ravel()), np.arange(256)
                )
        np.testing.assert_array_equal(t, np.arange(128) % 2)

    def test_public(self):
        d = {
            k: np.zeros(512)
            for k in (
                "keys",
                "preferred",
                "transport",
                "cards",
                "query",
                "steps",
                "task",
                "general",
                "match",
                "mode",
                "allowed",
                "group",
            )
        }
        d.update(site=np.repeat(["north", "south"], 256), target=np.arange(512))
        v = p.public(d)
        self.assertFalse({"mode", "match", "allowed", "group", "target"} & v.keys())
        np.testing.assert_array_equal(v["train"], np.arange(256))
        d["site"][3] = "south"
        with self.assertRaises(ValueError):
            p.public(d)
