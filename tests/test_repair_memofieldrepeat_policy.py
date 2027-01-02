import unittest

import numpy as np
import rtm_repair_memofieldrepeat_policy as p


class Copies(unittest.TestCase):
    def test_weighted_events(self):
        law = p.probabilities((8, 3, 1), np.array([0.5, 1.0, 0.0]))
        np.testing.assert_array_equal(law.sum(0), 1)
        np.testing.assert_array_equal(
            np.flatnonzero(law[:, 0]), [0, 1, 3, 4, 8, 9, 11, 12]
        )
        np.testing.assert_array_equal(law[[12, 0], [1, 2]], 1)

    def test_repeated(self):
        f = np.array([0, 0.33, 1 / 3, 0.5, 1.0])
        target = p.audit.integrate(f, 3)
        np.testing.assert_allclose(p.integrate(f, (4, 4, 4)), target)
        np.testing.assert_allclose(p.integrate(f, (1, 1, 1)), target)
        # With zero drift, the event with eight copies decides even at f=0.
        np.testing.assert_allclose(p.integrate(f, (8, 3, 1))[0, 0], p.QUALITY / 20)
