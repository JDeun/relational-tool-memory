import unittest

import numpy as np
from rtm_repair_memobitloss_policy import build
from rtm_repair_memobitloss_score import compare
from rtm_repair_memobitloss_verify import verify
from test_repair_memogapcheck_score import run


class Whole(unittest.TestCase):
    def test_compare(self):
        h, d, x, a, z, record = run()
        choices = np.stack([a["choice"]] * 2)
        y = build(d, h, {"choice": choices}, [x, x])
        score = compare(y, h, z, record, 0)
        verify(d, [x, x], choices, y, h, z, record, score, 0)
        y["decisions"][0, 0, 7, 1, 0, 1] ^= True
        with self.assertRaises(AssertionError):
            verify(d, [x, x], choices, y, h, z, record, score, 0)

    def test_omit_query(self):
        from rtm_repair_memobitloss_verify import agreement

        d = np.zeros((2, 8192, 2, 8, 2), bool)
        h = {
            "order": np.tile(np.arange(128), 64)[None],
            "gate": np.zeros((1, 2, 8192, 5), int),
            "actions": np.zeros((2, 128, 3, 8, 26), bool),
        }
        keep = np.tile(np.arange(8) > 0, (2, 128, 1))
        d[:, :, :, 0, 0] = True
        d[0, 2, 1, 4, 0] = True
        out = agreement(h, d, keep, 0)
        np.testing.assert_equal(out[0, 1], [0, 1, 1])
        self.assertEqual(out.sum(), 2)
