import unittest

import numpy as np
import rtm_repair_forwardsource_verify as v
from rtm_repair_forwardsource_tools import second


class PairedSource(unittest.TestCase):
    def test_identity(self):
        d = v.io.load(v.src.DEST, v.PINS[7369])
        r = np.random.default_rng(7380)
        raw = r.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8)
        raw[:, :, :, :, 0] = raw[:, :1, :1, :, 0]
        raw[:, :, 1, :, 3] = raw[:, :, 0, :, 3]
        raw[:, :, :, :, 251] = np.sign(d["score"][0, :2])[None, None, :, :]
        f = {"raw": raw, "passed": np.array([True, False])}
        inputs = second(d)
        z = v.p.freeze(inputs, d, f)
        y = v.s.evaluate(d["index"], d["truth"], z)
        v.compare(v.verify(d["index"], d["truth"], f), y)
        inputs["agree"][0] = False
        with self.assertRaises(ValueError):
            v.p.freeze(inputs, d, f)

    def test_first_check(self):
        self.assertEqual(v.p.observed().shape, (2, 4, 2))
        with self.assertRaises(ValueError):
            v.p.update(np.ones(2), np.zeros(1))
