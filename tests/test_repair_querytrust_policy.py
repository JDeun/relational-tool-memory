import unittest

import numpy as np
from rtm_repair_querytrust_policy import transfer


class Transfer(unittest.TestCase):
    def test_visible(self):
        inputs = np.array(
            [[str(k), str(k + 100 * v)] for k in range(16) for v in (0, 0, 1, 1)]
        )
        d = {"historyExample": inputs, "gram": np.tile(np.eye(4), (16, 4, 1, 1))}
        f = {
            "bank": np.zeros((2, 4, 25, 128), np.int8),
            "choice": np.zeros((2, 50, 128), np.int8),
            "labels": np.tile([1, 1, -1, -1], (4, 16)),
        }

        def run(group, b, x):
            return str(int(x) + 100 * b)

        args = d, f, np.zeros(12), np.full((2, 17), 0.5), run
        got = transfer(*args)
        np.testing.assert_array_equal(got["q"], 0.5)
        np.testing.assert_array_equal(got["state"][..., 3, :], got["state"][..., 6, :])
        f["choice"][1, 7, 0] = 1
        with self.assertRaisesRegex(ValueError, "controls"):
            transfer(*args)
