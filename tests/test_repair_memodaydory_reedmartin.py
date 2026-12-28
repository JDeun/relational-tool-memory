import unittest

import numpy as np
import rtm_repair_memodaydory_reedmartin as t


class Policy(unittest.TestCase):
    def test_opposite(self):
        w = np.zeros((1, 2, 9, 4))
        w[0, :, 1, 0] = 0.3
        w[0, 0, 0, 0] = 0.2
        w[0, 1, 2, 0] = 0.2
        self.assertEqual(t.choose(w, "find", None)[0], 1)
        self.assertEqual(t.choose(w, "state", None)[0], 2)

    def test_invariance(self):
        rng = np.random.default_rng(86111)
        w = rng.random((40, 2, 9, 4))
        w /= w.sum((1, 2, 3), keepdims=True)
        np.testing.assert_array_equal(
            t.choose(w, "state", None), t.choose(w[:, ::-1], "state", None)
        )
