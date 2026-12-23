import unittest

import numpy as np
from rtm_repair_memodaycadence_score import changes


class MonitoringTest(unittest.TestCase):
    def test_efficiency_requires_both(self):
        base = np.full((2, 4, 64), 600)
        recent = base.copy()
        recent[:, 3] += 10
        any_signal = np.ones((2, 64, 10), int)
        sparse = any_signal.copy()
        sparse[:, :, 7:] = -1
        s = changes(recent, base, (any_signal, sparse))
        self.assertTrue(s["efficient"])
        np.testing.assert_allclose(s["extraCI"], 10 / 1024)
        self.assertFalse(changes(base, base, (any_signal, sparse))["efficient"])
        sparse[0, 1, 7] = 0
        self.assertFalse(changes(recent, base, (any_signal, sparse))["efficient"])
