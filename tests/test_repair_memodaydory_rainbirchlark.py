import unittest

import numpy as np
import rtm_repair_memodaydory_rainbirchlark as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(195956001)
        for k in range(8):
            m.trial(195956001 + 100 * k, k, trained, 32)

    def test_inputs(self):
        R, _f, p = m.device(195956001, 0, True, 0.1)
        np.testing.assert_allclose(p.sum(2), 1.0)
        self.assertIs(m.shift.device, m.original)
        self.assertEqual(R.shape, p.shape)
