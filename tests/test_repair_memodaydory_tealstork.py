import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_tealstork as t


class Latest(unittest.TestCase):
    def test_tie(self):
        ev = SimpleNamespace(i=np.array([0, 7]))
        scores = np.zeros((2, 8))
        self.assertEqual(t.select(False, ev, scores).tolist(), [2, 0])
        self.assertEqual(t.select(True, ev, scores).tolist(), [7, 5])

    def test_long(self):
        par = {"route": [0.6, 0.08, 0, 1]}
        ctx = 0, 1, np.array([0.3, -0.1])
        self.assertEqual(
            t.layer3.route(t.confirm(ctx, par, False), par, "external")[0], 0
        )
        self.assertEqual(
            t.layer3.route(t.confirm(ctx, par, True), par, "external")[0], 1
        )
