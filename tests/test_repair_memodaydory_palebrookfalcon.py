import unittest

import numpy as np
import rtm_repair_memodaydory_palebrookfalcon as b


class Gate(unittest.TestCase):
    def test_safe(self):
        for k in range(8):
            s = b.trial(168356001 + k, k, 80)
            self.assertEqual(s["groups"]["none"][0][3], 0)

    def test_public(self):
        w = b.a.Task(168356101, 0, 32).observe()
        self.assertTrue(b.stable(w)[0].all())

    def test_new(self):
        w = b.a.Task(168356102, 4, 60).observe()
        p = w._replace(lam=np.ones_like(w.u))
        self.assertTrue((b.select(p)[0] == 3).all())
