import unittest

import numpy as np
import rtm_repair_memobounds_policy as p


class Mechanisms(unittest.TestCase):
    def test_no_reranking(self):
        z = {
            "read": np.ones((2, 32, 2, 2, 2, 2), np.int8),
            "ignore": np.zeros((2, 32, 2, 2, 2), np.int8),
            "sim": np.ones((32, 2, 2)),
        }
        z["read"][:, :, :, 1] = -1
        t = np.zeros((1, 4), int)
        a = np.ones_like(t)
        rates = p.scenarios(z, np.arange(4), t, a, t, np.ones((1, 1)))
        np.testing.assert_allclose(rates[0, ..., :3], 0.25)
        np.testing.assert_allclose(rates[0], rates[2])
        np.testing.assert_allclose(rates[1], 0.0)
        np.testing.assert_allclose(rates[..., 3], 0.0)
