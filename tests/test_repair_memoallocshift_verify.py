import unittest

import numpy as np
import rtm_repair_memoallocshift_score as s
import rtm_repair_memoallocshift_verify as v
from test_repair_memoallocshift_policy import fixture


class TestBoth(unittest.TestCase):
    def test_rebuild(self):
        test, _ = fixture()
        test["vote"] = np.tile(s.equal.target()[None, :, :, None], (2, 1, 1, 36))
        first, second = [{k: x[..., :n] for k, x in test.items()} for n in (20, 24)]
        a, b = v.p.risk.fit(first, second)
        z = v.p.policy(test, {"bounds": a, "values": b})
        y = s.evaluate(z, test)
        metrics = v.verify({}, first, second, test, z, y)
        self.assertEqual(len(metrics), 4)
        y["riskoverall"][0, 0, 0, 0, 0] += 1
        with self.assertRaises((ValueError, AssertionError)):
            v.verify({}, first, second, test, z, y)
