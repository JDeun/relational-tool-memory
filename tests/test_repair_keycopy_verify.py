import unittest

import numpy as np
import rtm_repair_keycopy_verify as v


class Independent(unittest.TestCase):
    def test_random(self):
        d = v.io.load(v.src.DEST, v.PINS[7399])
        route = d["route"]
        g = v.io.load(v.p.guard.DEST, v.PINS[7384])
        truth = v.io.load(v.src.prior.DEST, v.PINS[7369])["truth"]
        rng = np.random.default_rng(7404)
        z = {
            "passed": np.array([True, False]),
            "cross": v.p.old.route_keys(g, d["key"]),
            "allow": g["allow"][:, 1],
            "variants": rng.integers(-1, 2, (2, 9, 160, 2)),
            "votes": rng.integers(-1, 2, (2, 160, 2, 9)),
        }
        p = v.p.guard.law(v.p.guard.environments()) @ z["allow"]
        v.compare(v.independently(route, z, p), v.s.evaluate(route, truth, z))

    def test_directions(self):
        r = np.column_stack((list(np.ndindex(40, 2, 2, 2)), np.zeros(320, int)))
        rng = np.random.default_rng(7404)
        x = {
            "logits": rng.normal(size=(25, 320, 2)),
            "hidden": rng.normal(size=(320, 32)),
        }
        y = v.p.fit(r[:64, :4], x)
        v.audit_votes(r, x, y["selected"], y["votes"])
        y["votes"][44, 0, 7] *= -1
        with self.assertRaises(AssertionError):
            v.audit_votes(r, x, y["selected"], y["votes"])
