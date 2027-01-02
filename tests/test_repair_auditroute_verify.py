import unittest

import numpy as np
import rtm_repair_auditroute_verify as v


class Replay(unittest.TestCase):
    def test_unequal_order(self):
        rng = np.random.default_rng(7422)
        ix = rng.permutation(128)
        route = np.array([(*key, -1) for key in np.ndindex(40, 2, 2, 2)])
        route[64:, 4] = np.repeat(ix, 2)
        truth = rng.choice([-1, 1], 128)
        d = {"index": np.arange(128)[:, None] % 8, "truth": np.stack([truth, -truth])}
        f = {
            "inside": rng.choice([-1, 1], (2, 128, 4, 2, 2)),
            "off": rng.choice([-1, 1], (2, 128)),
            "direct": rng.choice([-1, 1], (128, 4, 2, 2)),
            "passed": np.ones(2, bool),
        }
        z = {
            "votes": rng.choice([-1, 0, 1], (2, 128, 2, 2, 6)),
            "passed": np.ones(2, bool),
        }
        h = rng.random((6, 2))
        x, k = v.independent(d, f, {"route": route}, z, h)
        r = v.s.evaluate(
            {**v.p.connect(ix, d["index"], f, z), "history": h}, d["truth"], route
        )
        v.compare(
            r,
            {
                "groups": x,
                "numbers": k,
                "neutral": np.full(2, 0.5),
                **v.gates(x, z["passed"]),
            },
        )
