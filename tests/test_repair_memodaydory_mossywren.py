import unittest

import numpy as np
import rtm_repair_memodaydory_mossywren as x


class Match(unittest.TestCase):
    def test_matches(self):
        cues = x.g.f.S
        par = {"eps": 0.17, "route": [0.6, 0.0, 0.0, 0.4]}
        ctx = (np.eye(35)[3], np.eye(35)[28], np.array([0.2, 0.6]))
        a = x.layer3.plan(ctx, par, 0.83, cues, "table")
        b = x.layer3.plan(ctx, par, 0.83, cues, "external")
        self.assertEqual(a[1], 2)
        np.testing.assert_allclose(a[0], b[0], atol=1.0e-13)
        self.assertEqual(x.layer3.route(ctx, par, "no_recent")[0], 1)
