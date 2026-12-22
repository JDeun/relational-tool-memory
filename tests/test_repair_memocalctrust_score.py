import unittest

import numpy as np
import rtm_repair_memocalctrust_score as s


class Decisions(unittest.TestCase):
    def test_truth(self):
        v = np.broadcast_to(np.array([1, -1])[:, None, None], (2, 64, 2, 4, 9))
        x = s.p.policy({"support": np.zeros((64, 2, 4, 2, 3, 2), int)})
        y = s.evaluate({"vote": v}, x)
        np.testing.assert_allclose(y["overall"][0, 0, :, 0, 2], 1)
        np.testing.assert_allclose(y["overall"][0, 2, :, 0, 2], 0.5)
        np.testing.assert_allclose(y["overall"][0, 1, :, 0, 3], s.p.QUALITY)
        np.testing.assert_allclose(y["overall"][0, 1, :, 0, 0], [0.75, 0.8, 1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            s.table(np.zeros(1), np.ones(1))
