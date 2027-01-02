import unittest

import numpy as np
import rtm_repair_memodaydory_peachfinch as p


class Marginal(unittest.TestCase):
    def test_symmetric(self):
        q = np.eye(4)
        ref = p.predictions(q)[0]
        scores = p.scores(q, ref)
        self.assertTrue((scores[:, 3:] == 0).all())
        self.assertTrue((scores[:, 1] <= scores[:, 0]).all())

    def test_reset(self):
        np.testing.assert_allclose(p.transfer(np.eye(4), p.w.UNIFORM), 0.25)
