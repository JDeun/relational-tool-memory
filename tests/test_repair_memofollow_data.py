import unittest

import numpy as np
import rtm_repair_memofollow_data as p


class Conditions(unittest.TestCase):
    def test_answer(self):
        x = np.array([[[1, 0, 1, 1, 1], [0, 0, 0, 0, 0]]] * 8)
        np.testing.assert_array_equal(
            p.answers(x, np.arange(8)),
            [[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [1, 1], [0, 1], [1, 0]],
        )

    def test_visibility(self):
        d = {
            "bits": np.zeros((256, 8, 5), int),
            "train": np.zeros((128, 8), int),
            "steps": np.tile(np.arange(1024), (2, 1)).reshape(-1, 16),
            "conditions": np.arange(256),
            "language": np.zeros(256),
            "general": np.arange(120),
            "kind": 1,
            "group": 2,
            "target": 3,
        }
        v = p.public(d)
        self.assertFalse({"kind", "group", "target"} & v.keys())
        d["steps"][0, 0] = 1024
        with self.assertRaises(AssertionError):
            p.public(d)
