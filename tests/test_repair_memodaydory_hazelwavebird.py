import unittest

import numpy as np
import rtm_repair_memodaydory_hazelwavebird as t


class SinglePass(unittest.TestCase):
    def test_uniform(self):
        q = t.j.b.start(np.zeros(16))
        g = np.ones(10) / 10
        state = t.pack(g, q)
        self.assertEqual(sum(x.size for x in state), 874)
        self.assertTrue(np.allclose(q, t.unpack(state)[1]))

    def test_history(self):
        s = 274966001
        weights, _ = t.f.develop(s + 30000, 1)
        model = t.b.reader(s + 40000, weights, 1)
        row = t.trial(s, 4, "switch", False, t.j.h.fit(s), weights, model)
        self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])
        self.assertTrue(0 <= row["certified"] <= 24)
