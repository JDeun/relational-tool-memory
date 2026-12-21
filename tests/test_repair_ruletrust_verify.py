import unittest

import numpy as np
import rtm_repair_ruletrust_verify as v


class Audit(unittest.TestCase):
    def test_synthetic(self):
        rng = np.random.default_rng(7350)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        idx = rng.permutation(idx)
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        passed = np.array([True, False])
        c = rng.integers(3, size=(16, 4, 2))
        c[:2] = 3
        f = v.p.plans(c, rng.integers(4, size=c.shape))
        x = v.s.integrate(f)
        x.pop("edit")
        y = v.s.grade(idx, {"raw": raw, "passed": passed}, x)
        z = v.reduce_votes(idx, raw, f)
        x["groups"] = y["groups"]
        v.compare(x, z)
        y.pop("groups")
        v.compare(y, v.gates(x["groups"], passed))

    def test_observations(self):
        d = v.p.inputs()
        x = v.p.plans(*v.p.observations(d))
        v.verify(d, x)
