import unittest

import numpy as np
import rtm_repair_keyuse_verify as v


class Independent(unittest.TestCase):
    def test_change(self):
        rng = np.random.default_rng(7395)
        d = v.io.load(v.src.DEST, v.PINS[7390])
        r = d["route"]
        gold = v.io.load(v.src.prior.DEST, v.PINS[7369])["truth"]
        f = v.io.load(v.p.guard.DEST, v.PINS[7384])
        z = {
            "votes": rng.integers(-1, 2, (2, 160, 2, 5)),
            "variants": rng.integers(-1, 2, (2, 9, 160, 2)),
            "cross": v.p.route_keys(f, d["key"]),
            "passed": np.array([True, False]),
            "allow": f["allow"][:, 1],
        }
        risk = v.p.guard.law(v.p.guard.environments()) @ z["allow"]
        v.compare(v.replay(r, z, risk), v.s.evaluate(r, gold, z))

    def test_same(self):
        r = np.column_stack((list(np.ndindex(40, 2, 2, 2)), np.zeros(320, int)))
        x = np.zeros((23, 320, 2))
        h = np.random.default_rng(7395).normal(size=(320, 4))
        z = v.p.train(r[:64, :4], x, h)
        v.verify_votes(r, x, h, z["selected"], z["votes"])
        self.assertEqual(z["selected"], 0)
