import unittest

import numpy as np
from rtm_repair_memodayrepeatflip_score import assess, reader


class TransferTest(unittest.TestCase):
    def test_independent_gates(self):
        x = np.full((2, 2, 4, 4, 64), 2000)
        x[:, :, 0, 3] += 21
        result = assess(x)
        self.assertTrue(result["transfer"].all())
        self.assertFalse(result["unique"].any())
        x[:, :, 0, 3] += 20
        self.assertTrue(assess(x)["unique"].all())

    def test_readers(self):
        future = np.tile([5, 1], (64, 4, 1))
        contrast = future.transpose(0, 2, 1)
        scores = np.zeros((64, 9, 4, 8))
        scores[:, 3, :, 5] = 1
        scores[:, 4, :, 1] = 1
        source = np.tile([1, 0], (64, 128, 4))
        choice = np.stack([source, 1 - source, source, source])
        hits = reader(future, {"scores": scores}, contrast, source, choice)
        np.testing.assert_array_equal(hits[[0, 1, 3], 0], 4096)
        np.testing.assert_array_equal(hits[[0, 1, 3], 1], 0)
        np.testing.assert_array_equal(hits[2], 2048)
