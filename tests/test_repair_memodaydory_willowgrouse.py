import unittest

import numpy as np
import rtm_repair_memodaydory_willowgrouse as t


class Fit(unittest.TestCase):
    def test_exact(self):
        x = np.eye(4)
        law = t.em(t.features(x, x[::-1])).reshape(4, 4)
        np.testing.assert_allclose(law, t.REVERSE)

    def test_empty(self):
        prob = t.evidence(np.zeros((2, 0), dtype=int))
        np.testing.assert_allclose(prob, 0.25)

    def test_likelihood(self):
        _, _, cdf = t.channel()
        self.assertEqual(len({c[-1] for c in cdf}), 1)
