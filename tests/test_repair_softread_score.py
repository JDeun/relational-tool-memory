import unittest

import numpy as np
import rtm_repair_softread_score as s


class Score(unittest.TestCase):
    def test_bounds(self):
        x = np.zeros((24, 2, 310)) + 0.5
        x[..., 0] = 0.53
        self.assertTrue(s.summarize(x)["both"])
        for i in (1, 3, 4, 5, 85, 86, 166, 167, 168, 169, 309):
            y = x.copy()
            y[:, 0, i] = 0.521
            self.assertFalse(s.summarize(y)["both"])
        x[..., 2] = 1
        self.assertTrue(s.summarize(x)["both"])

    def test_one_operation_drives_result(self):
        x = np.full((24, 2, 310), 0.5)
        x[..., 0] = 0.55
        x[..., 10] = 0.55
        x[0, :, 10] = 0
        self.assertFalse(s.summarize(x)["both"])
        with self.assertRaises(ValueError):
            s.summarize(x[:16])
