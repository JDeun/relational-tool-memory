import unittest

import numpy as np
from rtm_repair_followon_verify import compare


class Check(unittest.TestCase):
    def test_recheck_permutation_and_restore(self):
        x = np.zeros((40, 128, 2, 2))
        x[20, :, 0, 0] = 1
        group = np.repeat(np.arange(8), 16)
        x[34, group == 2] = x[20, group == 2]
        first = np.zeros((47, 128))
        signal = np.zeros((8, 128))
        a = np.zeros(2)
        initial = (first, a, a, a, a, a, signal)
        votes = x[19:, :, 0, 0]
        fixed = {k: a[None] for k in ("restore", "damaged", "extra", "repair")}
        fixed.update(
            choice=np.zeros((1, 55, 128)),
            residual=votes[None, :8],
            late=np.zeros((1, 8, 128)),
            signal=signal,
        )
        raw = {"logits": x}
        result = (initial, a, votes)
        compare(fixed, 0, result, raw, group)
        for k in ("repair", "residual", "late", "choice"):
            bad = fixed[k].copy()
            bad.flat[-1] = 3
            with self.assertRaisesRegex(ValueError, k):
                compare({**fixed, k: bad}, 0, result, raw, group)
        x[39, 0, 1, 0] = 1.0
        with self.assertRaisesRegex(ValueError, "repair"):
            compare(fixed, 0, result, raw, group)
