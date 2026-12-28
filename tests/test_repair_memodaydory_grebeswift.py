import unittest

import numpy as np
import rtm_repair_memodaydory_grebeswift as a


class Priors(unittest.TestCase):
    def test_counts(self):
        self.assertAlmostEqual(a.PRIOR[0], 1 / 9)
        np.testing.assert_allclose(a.PRIOR, a.PRIOR[::-1])
        self.assertTrue(np.all(a.PRIOR > 0))

    def test_singleton(self):
        np.testing.assert_allclose(
            a.h.change(np.ones((4, 81)), initial=a.PRIOR), a.PRIOR
        )
