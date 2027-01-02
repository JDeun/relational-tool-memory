import unittest

import numpy as np
from rtm_change_memory import Cells, start
from rtm_change_value import VARIANTS, plans, trial, world
from rtm_change_world import Query


class ValueTests(unittest.TestCase):
    def test_counterexample(self):
        q = np.array([[0.42, 0.5, 0.1]])
        r = np.tile(q[:, None, None, :], (1, 3, 2, 1))
        r[0, 0, :, 0] = [0.086 / 0.58, 0.334 / 0.42]
        act = plans(q, r, 0)
        self.assertEqual(act["now"][0], 1)
        self.assertEqual(act["info"][0], 0)
        self.assertEqual(act["full"][0], 0)

    def test_drift_with_no_information(self):
        q = np.array([[0.4, 0.5, 0.1]])
        r = np.tile(q[:, None, None, :], (1, 3, 2, 1))
        r[0, 0, :, 0] = 0.8
        act = plans(q, r, 0)
        self.assertEqual(act["info"][0], 1)
        self.assertEqual(act["full"][0], 0)

    def test_actual_updates(self):
        start(744)
        models = [Cells(), Cells()]
        a, y, coins = world(11, 4)
        logs = {k: trial(models, k, a, y, lambda: Query(coins)) for k in VARIANTS}
        self.assertEqual(logs["external"], logs["joint"])
        self.assertEqual(logs["skip"]["q"], logs["joint"]["q"])
        self.assertNotEqual(logs["skip"]["r"], logs["joint"]["r"])
