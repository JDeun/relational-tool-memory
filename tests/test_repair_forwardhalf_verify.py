import unittest

import numpy as np
import rtm_repair_forwardhalf_verify as v


class Budget(unittest.TestCase):
    def test_independent(self):
        d = v.io.load(v.src.DEST, v.PINS[7369])
        rng = np.random.default_rng(7377)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8)
        raw[:, :, 1, :, :4] = raw[:, :, 0, :, :4]
        raw[:, :2, :, :, 249] = np.sign(d["score"][0, :2])[None, :, None, :]
        passed = np.array([False, True])
        f = v.p.plans(d, {"raw": raw, "passed": passed})
        idx, truth = d["index"], d["truth"]
        result = v.assess(idx, truth, raw, passed)
        v.compare(result, v.s.evaluate(idx, truth, f))
        result["groups"].fill(1)
        with self.assertRaises(ValueError):
            v.inspect(result)

    def test_ignored(self):
        d = v.io.load(v.src.DEST, v.PINS[7369])
        d.pop("truth")
        d.pop("observed")
        d.pop("ticket")
        raw = np.zeros((2, 4, 2, 128, 252), np.int8)
        b = v.p.plans(d, {"raw": raw, "passed": np.ones(2, bool)})
        raw[:, 2, 1, :, 5] = 1
        z = v.p.plans(d, {"raw": raw, "passed": np.ones(2, bool)})
        np.testing.assert_array_equal(b["before"], z["before"])
        self.assertTrue(np.any(b["after"] != z["after"]))
