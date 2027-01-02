import unittest

import numpy as np
import rtm_repair_memodaydory_dovefieldrail as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(192156001)
        for k in range(8):
            m.trial(192156001 + 100 * k, k, trained, 32)

    def test_uninformative(self):
        gain, post = m.value(0.25, np.full((2, 4), 0.25))
        self.assertEqual(gain, 0.0)
        np.testing.assert_array_equal(post, 0.25)
