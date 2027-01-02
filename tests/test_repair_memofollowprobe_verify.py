import unittest

import numpy as np
from rtm_repair_memofollowprobe_verify import differences, table_from


class Recount(unittest.TestCase):
    def test_independent(self):
        x = np.zeros((2, 23))
        x[1, 0] = 10
        x[0, 0] = 2
        x[0, 11] = 7
        x[1, 21] = 4
        np.testing.assert_array_equal(differences(x) * 32768, [8, 10, 10, 10, 3])

    def test_table(self):
        b = np.tile(
            np.array([[1, 1 - i // 2 % 2, 0, i % 2, i // 4] for i in range(7, -1, -1)]),
            (128, 1, 1),
        )
        a = np.zeros((2, 128, 8, 23), int)
        a[:, :, 3] = 1
        t = table_from(b, a)
        self.assertTrue(t[:, :, 1, 0].all())
        self.assertEqual(t.sum(), 2 * 128 * 23)

    def test_stratify_on_case_axis(self):
        from rtm_repair_memofollowprobe_metrics import metrics
        from rtm_repair_memofollowprobe_verify import verify

        truth = np.zeros((8192, 2, 2), bool)
        pred = np.zeros((2, 8192, 2, 2, 2, 23), bool)
        pred[0, ::8, :, :, 0, 0] = 1
        choice = np.zeros((2, 8192, 2, 23), int)
        kind = np.arange(8192) % 8
        score = metrics(pred, truth, kind, choice)
        verify(pred, truth, kind, choice, score)
        np.testing.assert_array_equal(score["byKind"][:, 0], [[0, 4096], [4096, 4096]])
