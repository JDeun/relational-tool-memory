import unittest

import numpy as np
import rtm_repair_memodaydory_maplehawk as m


class Transfer(unittest.TestCase):
    def test_mixture(self):
        rng = np.random.default_rng(329)
        for e in m.h.TEST:
            data, _key = m.h.scene(rng, e)
            ref = m.h.direct(data)
            j, arms = m.inputs(data, m.support(rng, e))
            for k, z in ref.items():
                np.testing.assert_allclose(z, arms[k])
            np.testing.assert_allclose(m.estimate(j, np.ones((5, 3))), ref["mix"])
            for a in arms.values():
                np.testing.assert_allclose(a.sum((1, 2)), 1)

    def test_equal(self):
        a = m.trial(np.random.default_rng(142), m.h.TEST[0], 1, 2)
        self.assertEqual(a["mix"][0][0], a["random"][0][3])
