"""All 10 additional decisions are frozen without any outcome or pair labels."""

import unittest

import numpy as np
from rtm_repair_memodaykeys_policy import EDITS, decisions


class Mapping(unittest.TestCase):
    def test_choice_and_arm_order(self):
        test = np.tile([7, 5], (32, 1))
        one = np.eye(8, dtype=np.float32)
        shape = (3, 256, 32, 8)
        raw = {
            "mass": np.ones((3, 3, 256, 8, 3)) / 3,
            "attn_logits": np.broadcast_to(one[:3, None, None, :], (3, 3, 256, 32, 8)),
        }
        raw["mass"][0, 0, :, :, 1] = 0
        raw["mass"][0, 0, :, :, 2] = 2 / 3
        for j, arm in enumerate(EDITS):
            raw["attn_" + arm] = np.broadcast_to(one[(j + 3) % 8], shape)
        pred = decisions(raw, test)
        self.assertEqual(pred.shape, (3, 10, 256, 32))
        np.testing.assert_array_equal(pred[0, :, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 5, 0])
        np.testing.assert_array_equal(pred[1, :, 0, 0], [0, 1, 2, 3, 4, 5, 6, 7, 7, 0])
        raw["attn_swapKV"] = one
        with self.assertRaises(ValueError):
            decisions(raw, test)
