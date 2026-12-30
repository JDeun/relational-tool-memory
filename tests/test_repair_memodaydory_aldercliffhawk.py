import unittest

import numpy as np
import rtm_repair_memodaydory_aldercliffhawk as c


class Mixing(unittest.TestCase):
    def test_new_winner(self):
        a = np.array([[0.51, 0.1, 0.39], [0.5, 0.25, 0.25]])
        b = a[:, [1, 0, 2]]
        self.assertEqual((a + b)[0].argmax(), 2)
        np.testing.assert_allclose(c.strength(a, [0, 1]), 0.38)

    def test_run(self):
        s = 219356001
        row = c.trial(s, 0, c.core.a.c.fit(s + 50), c.core.sensor.learn(s), 64)
        self.assertEqual(len(row["info"]["unseen"]), 56)
        self.assertEqual(row["scores"]["pairmix"], row["scores"]["pairdirect"])
