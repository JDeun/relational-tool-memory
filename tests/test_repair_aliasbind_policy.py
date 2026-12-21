import unittest

import numpy as np
import rtm_repair_aliasbind_policy as p


class Control(unittest.TestCase):
    def test_paired(self):
        logits = np.zeros((3, 64, 2, 2))
        logits[:, 0, 0, 0] = [2, -2, 2]
        logits[:, 1, 0, 1] = 2
        logits[:, 2, 1, 1] = 1e-13
        raw = {
            "logits": logits,
            "ordinaryFirst": np.zeros(6),
            "ordinaryLast": np.zeros(6),
            "ordinaryError": np.zeros(6),
        }
        choices, _, checks = p.choose(raw, [1, 0], np.ones(64))
        np.testing.assert_array_equal(choices[0, 1, :3], [-1, -1, 0])
        np.testing.assert_array_equal(choices[2, 1, :3], [-1, 1, 0])
        np.testing.assert_array_equal(checks, [0, 0, 0, 0, 1, 1])

    def test_conflicting_history(self):
        raw = {"receipts": np.zeros((3, 64, 3)), "binding": np.zeros((3, 64))}
        data = {
            "index": np.zeros((64, 4), int),
            "signal": np.broadcast_to(np.array([1, -1])[:, None], (8, 2, 4)),
        }
        with self.assertRaises(ValueError):
            p.check_receipts(raw, data)
