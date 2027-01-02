import unittest

import numpy as np
from rtm_repair_memodayneutral_policy import compare, neutral
from rtm_repair_memodayneutral_score import grade


class Neutral(unittest.TestCase):
    def test_cancels_bias(self):
        options = np.asarray([[0, 1]])
        reference = np.asarray([[1.0, 20.0]])
        for extra, answer in (([0.0, 0.0], 0), ([1.0, 0.0], 0), ([0.0, 1.0], 1)):
            np.testing.assert_array_equal(
                neutral(reference + extra, reference, options), [answer]
            )

    def test_pair_order_and_repair(self):
        future = np.broadcast_to([6, 2], (64, 4, 2))
        choice = np.arange(64) % 2
        raw = np.zeros((64, 7, 5, 8))
        raw[..., 2] = 10
        raw[:, [1, 3], :, 6] += 1
        raw[:, [2, 4], :, 2] += 1
        raw[:, 5] = raw[np.arange(64), 2 - choice]
        raw[:, 6] = raw[np.arange(64), 1 + choice]
        pred, repair = compare(raw, future)
        s = grade(
            pred[None], repair[None], future, choice, future[np.arange(64), :, choice]
        )
        np.testing.assert_array_equal(s["joint"][0, :, 0], [0, 256, 256])
        np.testing.assert_array_equal(s["restored"][0], [256, 256])
        np.testing.assert_array_equal(s["hits"][0, :, 0], [128, 256, 256])
        self.assertTrue(s["gain"][0])
