import unittest

import numpy as np
import rtm_repair_memodaydory_glenpipit as g


class Active(unittest.TestCase):
    def test_value(self):
        a = g.run(np.random.default_rng(88103), None, 2, 4)
        self.assertGreaterEqual(a["global_gain"][4], max(t[4] for t in a.values()))

    def test_independent(self):
        p = np.array([[[0.4, 0.2, 0.1, 0.3]]])
        np.testing.assert_allclose(g.correct(p, p), [[[0.6, 0.5, 0.4]]])
