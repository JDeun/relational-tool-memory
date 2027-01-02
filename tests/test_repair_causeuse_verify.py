import unittest

import numpy as np
from rtm_repair_causeuse_verify import validate


class Validate(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [[str(i), str(i + v)] for i in range(16) for v in [0, 0, 1, 1]]
        )
        self.rebuilt = np.zeros((4, 16)), np.zeros((3, 4)), np.ones((2, 2))
        self.policy = dict(zip(("q", "state", "bank"), self.rebuilt, strict=True))
        self.policy["replies"] = self.rows[:, 1].reshape(16, 2, 2).transpose(0, 2, 1)
        signs = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]])
        self.policy["matches"] = np.broadcast_to(
            signs[:, :, None, None] * np.array([1, -1])[None, None, :, None],
            (4, 2, 2, 16),
        ).copy()

    def check(self):
        return validate(
            self.policy, self.rebuilt, self.rows, lambda g, b, x: str(int(x) + b)
        )

    def test_inspections(self):
        np.testing.assert_array_equal(self.check(), [64, 12, 4, 64, 256])
        self.policy["matches"][1, 0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.check()

    def test_corrupt_bank(self):
        self.policy["bank"] = -self.policy["bank"]
        with self.assertRaisesRegex(ValueError, "bank"):
            self.check()
