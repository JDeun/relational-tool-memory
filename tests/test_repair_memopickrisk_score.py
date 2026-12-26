import unittest

import numpy as np
from rtm_repair_memopickrisk_score import evaluate, p


class TestScore(unittest.TestCase):
    def test_actions(self):
        v = np.zeros((2, 64, 2, 2, 2, 11))
        for t in range(2):
            v[:, :, :, t, :, 5] = 1 - 2 * t
            v[:, :, :, :, t, 6] = 1 - 2 * t
        x = {
            "older": np.ones((2, 64, 2, 2, 2, 2, 5, 4)),
            "vote": np.zeros((64, 2, 2, 2, 2)),
            "quality": p.QUALITY,
            "drift": p.DRIFT,
        }
        y = evaluate({"vote": v}, x)
        np.testing.assert_allclose(
            y["summary"],
            np.broadcast_to([0.875] * 4 + [0.5, 0.875, 0.75, 0.875, 0.5], (2, 2, 9)),
        )
        np.testing.assert_array_equal(y["keep"], False)

    def test_missing(self):
        with self.assertRaises(ValueError):
            evaluate({"vote": None}, {"older": np.ones(2)})
