import unittest

import numpy as np
import rtm_repair_memodaydory_rosebaywarbler as r


class Return(unittest.TestCase):
    def test_absent(self):
        self.assertEqual(r.proof(0)[0], 0)
        w = r.draw(166156001, 0, 20)
        np.testing.assert_allclose(r.direct(w.obs), r.values(w.obs)[1], atol=1e-12)

    def test_positive(self):
        self.assertGreater(r.proof(1)[0], 0)
        self.assertLess(r.proof(7)[2], 0)

    def test_evidence(self):
        for k in r.a.CASES:
            r.trial(166156101 + k, k, 20)
