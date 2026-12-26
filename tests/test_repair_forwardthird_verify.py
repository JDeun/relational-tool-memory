import unittest

import numpy as np
import rtm_repair_forwardthird_verify as v


class Replay(unittest.TestCase):
    def test_policy(self):
        a = v.p.policy()
        a["same"] = np.tile(np.eye(2, dtype=bool), (16, 1, 1))
        b = v.laws()
        np.testing.assert_array_equal(a["two"], b["two"])
        np.testing.assert_array_equal(a["rates"], b["rates"])
        np.testing.assert_allclose(v.s.select(a), b["source"], rtol=0, atol=1e-13)

    def test_random_log(self):
        d = v.io.load(v.src.DEST, v.PINS[7369])
        r = np.random.default_rng(7383)
        raw = r.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8)
        raw[:, :, :, :, 0] = raw[:, :1, :1, :, 0]
        raw[:, :, 1, :, 3] = raw[:, :, 0, :, 3]
        raw[:, :, :, :, 251] = np.sign(d["score"][0, :2])[None, None, :, :]
        passed = np.array([True, False])
        x = v.p.tools.second(d)
        z = v.p.base.freeze(x, d, {"raw": raw, "passed": passed})
        f = {**v.p.inspect(d, x), **v.p.policy()}
        idx, truth = d["index"], d["truth"]
        v.compare(
            v.validate(idx, truth, raw, passed, v.laws()["source"]),
            v.s.evaluate(idx, truth, z, f),
        )
