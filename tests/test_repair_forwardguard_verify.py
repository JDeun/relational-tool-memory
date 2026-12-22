import unittest

import numpy as np
import rtm_repair_forwardguard_verify as v


class Recount(unittest.TestCase):
    def test_panel(self):
        rng = np.random.default_rng(7386)
        d = v.io.load(v.p.src.DEST, v.PINS[7369])
        x = v.io.load(v.p.old.DEST, v.PINS[7378])
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 252), dtype=np.int8)
        raw[:, :, 1, :, 3] = raw[:, :, 0, :, 3]
        raw[..., 251] = np.sign(d["score"][0, :2])[None, None]
        x["inside"] = np.stack(
            [
                a[
                    x["update"][d["index"][:, :2] @ [2, 1]],
                    np.arange(128)[:, None, None, None],
                ]
                for a in raw[:, :, 0, :, 3]
            ]
        )
        f = {"raw": raw, "passed": np.array([True, False])}
        z = v.p.freeze(d, f, x, 0.03)
        idx, t = d["index"], d["truth"]
        v.compare(v.audit(idx, t, raw, 0.03, f["passed"]), v.s.evaluate(idx, t, z))

    def test_excess(self):
        with self.assertRaises(ValueError):
            v.check_bound(
                {"groups": np.ones((2, 12, 8, 8)), "known": np.ones(12) * 0.95}
            )
