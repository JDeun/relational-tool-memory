import unittest

import numpy as np
from rtm_repair_memopickgate_policy import policy


class TestPolicy(unittest.TestCase):
    def test_ties(self):
        raw = {"gate": np.broadcast_to([0.4, 0.4, 0.2], (64, 2, 2, 2, 2, 4, 3))}
        z = {"vote": np.zeros((2, 64, 2, 2, 2, 11))}
        z["vote"][..., 5:8] = [1, -1, 1]
        x = policy([raw, raw], z)
        np.testing.assert_allclose(x["extra"][..., 0], 0)
        np.testing.assert_allclose(x["extra"][..., 1], 0.2)

    def test_bad(self):
        with self.assertRaises(AssertionError):
            policy([{"gate": np.ones((64, 2, 2, 2, 2, 4, 3))}] * 2, {})
