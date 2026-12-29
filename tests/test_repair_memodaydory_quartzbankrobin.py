import unittest

import numpy as np
import rtm_repair_memodaydory_quartzbankrobin as t


class Version(unittest.TestCase):
    def test_no_signal(self):
        z = np.zeros((3, 16))
        np.testing.assert_allclose(t.version((z[0], z, z)), 0.55)

    def test_perfect(self):
        z = np.zeros((3, 16))
        np.testing.assert_allclose(t.version((z[0], z, z + 1)), 0.95)

    def test_reports(self):
        model = t.c.fit(177956001)
        for k in range(8):
            t.trial(177956101 + k, k, model, 48)
