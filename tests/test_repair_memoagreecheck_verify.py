import unittest

import numpy as np
from rtm_repair_memoagreecheck_metrics import metrics
from rtm_repair_memoagreecheck_verify import check, select
from rtm_repair_memoagreecheck_verify import identity as audit
from rtm_repair_memodispute_score import outcomes
from test_repair_memoagreecheck_policy import p, synthetic


class Audit(unittest.TestCase):
    def test_full(self):
        d, x, m = synthetic()
        h = {k: np.stack([v, v]) for k, v in p.decode(d, x, m).items()}
        audit(d, x, h, 0)
        t = (np.arange(1024).reshape(128, 8) % 2).astype(bool)
        keep, y, a = select(h, t)
        np.testing.assert_equal(a, outcomes(h["actions"], y))
        args = a, t, keep, np.arange(128) % 16, h["restored"], h["general"]
        check(*args, metrics(*args))
        h["actions"][0, 0, 1, 2, 18] ^= True
        with self.assertRaises(AssertionError):
            audit(d, x, h, 0)
