import unittest

import numpy as np
import rtm_repair_ruleonce_verify as v


class Audit(unittest.TestCase):
    def test_merge(self):
        rng = np.random.default_rng(7353)
        idx = np.array(list(np.ndindex(8, 2, 8)))
        idx[:, 2] %= 2
        raw = rng.integers(-1, 2, (2, 4, 2, 128, 251), dtype=np.int8)
        passed = np.array([True, False])
        old = v.p.trust.plans(*v.p.trust.observations(v.p.trust.inputs()))
        f = {**v.p.restrict(old), "raw": raw, "passed": passed}
        v.risk(f, old)
        x = v.s.prev.integrate({**old, "state": f["state"]})
        g = v.s.prev.grade(idx, f, x)["groups"]
        v.compare(
            v.combine(idx, old, f), {**x, "groups": g, **v.s.summarize(g, passed)}
        )
