import unittest

import numpy as np
from rtm_repair_memodayselectgain_fit import features, train


class Detector(unittest.TestCase):
    def test_held_out(self):
        r = np.random.default_rng(82)
        x = r.standard_normal((5, 2, 64, 4, 8)).astype(np.float32)
        c = r.standard_normal(x.shape).astype(np.float32)
        labels = r.choice([-1.0, 1.0], size=(5, 64, 4))
        _, initial = train(x, c, labels)
        labels[0] *= -1
        _, other = train(x, c, labels)
        np.testing.assert_array_equal(initial[:, 0], other[:, 0])
        self.assertFalse(np.array_equal(initial[:, 1], other[:, 1]))

    def test_exchange(self):
        x = np.arange(20).reshape(2, 10)
        c = -x
        np.testing.assert_array_equal(features(x, c), features(x[::-1], c[::-1]))
        self.assertFalse(features(x, x)[0].any())
        with self.assertRaises(ValueError):
            features(x, c[:1])
