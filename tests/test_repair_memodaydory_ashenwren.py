import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_ashenwren as r


class Regret(unittest.TestCase):
    def test_trade(self):
        event = SimpleNamespace(i=np.array([0]))
        a = np.array([[99, 0, 1, 0.7, 0.1, 0.2, 0.1, 0.2]])
        b = np.array([[0, 99, 0.1, 0.7, 0.9, 0.2, 0.3, 0.3]])
        val = r.robust(event, a, b)
        self.assertEqual(r.b.t.choose(event, val).item(), 3)
        self.assertTrue(np.allclose(val, r.robust(event, a + 8, b - 5)))
        self.assertEqual(r.b.t.choose(event, r.robust(event, a, a)).item(), 2)
