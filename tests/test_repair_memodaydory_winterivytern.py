import unittest

import numpy as np
import rtm_repair_memodaydory_winterivytern as w


class TestCrossover(unittest.TestCase):
    def test_feedback(self):
        seed = 254366001
        counts = w.m.train(seed, w.z.Clock)
        net = np.array([0.16, 0.76, -0.5, 2.0])
        result = w.validate(seed, 3, counts, net, net)
        s = result["scores"]
        self.assertEqual(s["same"][3], 0)
        self.assertEqual(s["cross"][3], s["analytic"][3])
        self.assertEqual(result["diag"]["revision"], 3)

    def test_future(self):
        mat = np.ones((2, 2, 4)) / 8
        state = w.start()
        net = np.array([0.1, 0.5, 0.3, 1.0])
        self.assertAlmostEqual(w.power(state, net, "normal", [], mat, 0), 0.0)
        self.assertAlmostEqual(w.power(w.t.start(), net, "full", [], mat, 0), 0.0)
