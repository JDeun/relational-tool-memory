import unittest

import numpy as np
import rtm_repair_memofieldcheck_score as s


def example():
    return {
        "vote": np.broadcast_to(np.array([1, -1])[:, None], (2, 64, 2, 2, 3)),
        "output": np.tile([1, -1], (64, 1)),
        "order": np.zeros((2, 64, 2, 2, 2, 3), np.int8),
    }


class Grades(unittest.TestCase):
    def test_versions(self):
        y = s.evaluate(example())["overall"]
        np.testing.assert_array_equal(y[:, 0], 1)
        np.testing.assert_array_equal(y[0, 1, 0, 0], [0.75, 0.5625, 0.75, 0.5625])
        np.testing.assert_array_equal(y[1, 1, 0, 2], [0.875, 0.75, 0.875, 0.75])

    def test_same_predicted_answer(self):
        x = example()
        x["output"][:] = 1
        g = s.evaluate(x)["groups"]
        np.testing.assert_array_equal(g[..., 2], 0.5)
        np.testing.assert_array_equal(g[..., 3], 0.25)
