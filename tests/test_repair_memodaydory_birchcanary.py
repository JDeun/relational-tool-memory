import unittest

import numpy as np
import rtm_repair_memodaydory_birchcanary as r


class Check(unittest.TestCase):
    def test_laws(self):
        np.testing.assert_allclose(r.P.sum(-1), 1)
        self.assertEqual(np.linalg.matrix_rank(r.P), 12)
        out = r.trial(101799001, 1)
        self.assertAlmostEqual(out["transfer"][2], np.log(16))

    def test_no_reveal(self):
        np.testing.assert_allclose(r.infer(np.ones((3, 22))), 1 / 22)
