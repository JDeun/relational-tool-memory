import unittest

import numpy as np
import rtm_repair_memodaydory_ridgewaterlark as a


class TypePrior(unittest.TestCase):
    def test_swap(self):
        self.assertEqual(a.proof()[1], ["4/5", "107/200"])

    def test_null(self):
        for k in (0, 1):
            job, _w, _act, _x, _y, pred, _err = a.run(170156001 + k, k, 80, a.d.COEF)
            np.testing.assert_array_equal(pred["memory"], pred["pooled"])
            np.testing.assert_array_equal(pred["independent"], pred["neither"])
            self.assertEqual(job.source, 1.0)

    def test_posterior(self):
        p = a.e.train(170156010)[0]
        for k in range(8):
            a.trial(170156101 + k, k, p, 36)
