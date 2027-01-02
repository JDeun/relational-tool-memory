import unittest

import numpy as np
import rtm_repair_forwardrisk_verify as v


class Verify(unittest.TestCase):
    def test_gates(self):
        g = np.random.default_rng(7389).random((2, 45, 8, 10))
        ok = np.array([True, False])
        v.compare(v.gates(g, ok), v.s.decisions(g, ok))

    def test_variant(self):
        d = v.io.load(v.p.prior.src.DEST, v.PINS[7369])
        x = v.io.load(v.p.prior.old.DEST, v.PINS[7378])
        idx, t = d["index"], d["truth"]
        rng = np.random.default_rng(7389)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8)
        raw[:, :, 1, :, 3] = raw[:, :, 0, :, 3]
        raw[..., 251] = np.sign(d["score"][0, :2])[None, None]
        x["inside"] = np.stack(
            [
                a[x["update"][idx[:, :2] @ [2, 1]], np.arange(128)[:, None, None, None]]
                for a in raw[:, :, 0, :, 3]
            ]
        )
        f = v.p.prior.freeze(d, {"raw": raw, "passed": np.ones(2, bool)}, x, 0.05)
        w = {"policy": rng.random((136, 4)), "env": v.p.calibrate()}
        y = v.s.evaluate(idx, t, f, w)
        np.testing.assert_allclose(
            v.independent(idx, t, raw, y["env"], w["policy"]),
            y["groups"],
            atol=1e-12,
            rtol=0,
        )
