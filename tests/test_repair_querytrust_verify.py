import unittest

import numpy as np
from rtm_repair_causeuse_policy import H, states
from rtm_repair_querytrust_verify import rebuild


class Replay(unittest.TestCase):
    def test_agreement(self):
        rng = np.random.default_rng(7176)
        gram = np.tile(np.eye(4), (16, 4, 1, 1))
        a = rng.normal(size=12)
        estimates = rng.random((2, 17))
        q, state = rebuild(gram, a, estimates)
        matches = (
            H[:, :, None, None] * np.array([1, -1])[None, None, :, None] * np.ones(16)
        )
        np.testing.assert_array_equal(state, states(q, matches, estimates))
        estimates[1, 1] = 2
        with self.assertRaises(ValueError):
            rebuild(gram, a, estimates)
