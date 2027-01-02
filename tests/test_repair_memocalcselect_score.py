import unittest

import numpy as np
import rtm_repair_memocalcselect_score as s


class Compare(unittest.TestCase):
    def test_anchor(self):
        v = np.broadcast_to(np.array([1, -1])[:, None, None], (2, 64, 2, 4, 9))
        x = s.p.policy({"support": np.zeros((64, 2, 4, 2, 3, 2), int)})
        y = s.evaluate({"vote": v}, {"accept": np.zeros((2, 2, 5, 8))}, x)
        np.testing.assert_allclose(y["known"][0, 0, 1, :, 0, 0], [0.75, 0.8, 1])
        np.testing.assert_allclose(y["unknown"][0, 0, 0, 0, :, 0, 0], 1)
        np.testing.assert_allclose(y["gain"], 0)
        np.testing.assert_array_equal(y["keep"], False)

    def test_ties(self):
        x = s.p.policy({"support": np.zeros((64, 2, 4, 2, 3, 2), int)})
        y = s.evaluate(
            {"vote": np.zeros((2, 64, 2, 4, 9))}, {"accept": np.ones((2, 2, 5, 8))}, x
        )
        np.testing.assert_allclose(y["groups"], 0.5)
