import unittest

import numpy as np
import rtm_repair_memodaydory_leatherjacket as m


class Test(unittest.TestCase):
    def test_projection(self):
        p = m.normalize(np.arange(9, 17))
        np.testing.assert_allclose(m.independent(p) @ m.TRIPLES, p @ m.TRIPLES)
        np.testing.assert_allclose(m.independent(m.independent(p)), m.independent(p))

    def test_history_permutation(self):
        obs = np.array([[1, -1, 1, 1], [-1, 1, 1, -1], [1, -1, -1, 1]])
        clone = obs[::-1]
        np.testing.assert_array_equal(m.fit(m.ARCHIVE, obs), m.fit(m.ARCHIVE, clone))

    def test_budget(self):
        chosen = m.decide(np.full((2, 16), 1 / 16))
        np.testing.assert_array_equal(chosen, [-1, -1])
