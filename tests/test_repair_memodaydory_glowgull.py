import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodaydory_glowgull as x


class Single(unittest.TestCase):
    def test_skip(self):
        e = SimpleNamespace(i=np.array([1]))
        y = np.arange(8)[None, :]
        self.assertEqual(
            x.restrict(None, None, e, y, y, None, None, None, None).item(), 7
        )

    def test_tie(self):
        a = x.a
        m = np.ones((1, 8), bool)
        v = np.arange(8)[None, :]
        self.assertEqual(a.choose(m, v, -v)[0].item(), 0)
        self.assertEqual(a.choose(m, v, v)[0].item(), 7)
