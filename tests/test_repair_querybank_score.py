import unittest

import numpy as np
from rtm_repair_querybank_counts import totals
from rtm_repair_querybank_score import evaluate


class Comparisons(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7172)
        self.d = rng.integers(-1, 2, (2, 50, 128))
        self.d[1, 9:22] = self.d[0, 9:22]
        self.index = np.array(list(np.ndindex(8, 2, 8)))
        self.index[:, 2] %= 2

    def test_reference(self):
        args = self.d, self.index, np.array([True, False])
        got = evaluate(*args)
        for k, x in totals(*args).items():
            np.testing.assert_allclose(got[k], x, atol=1e-12, rtol=0)

    def test_shared_text(self):
        self.d[1, 10, 0] = 1
        self.d[0, 10, 0] = -1
        with self.assertRaisesRegex(ValueError, "backbone"):
            evaluate(self.d, self.index, np.ones(2, bool))
