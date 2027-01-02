import unittest

import numpy as np
import rtm_repair_memodaydory_junehillchat as m


class TestStudy(unittest.TestCase):
    def test_routes(self):
        trained = m.a.c.fit(196756001)
        for k in range(8):
            m.trial(196756001 + 100 * k, k, trained, 32)

    def test_independent(self):
        (_, law, _), (P, Q) = m.scenario(196756080, 0, 0.5, 0.5)
        np.testing.assert_array_equal(P, Q)
        np.testing.assert_allclose(law.sum(-1), 1.0)

    def test_paired(self):
        self.assertEqual(
            m.paired(
                np.zeros(4),
                np.array([0, 1, 0, 1]),
                {"x": np.array([0, 0, 1, 1]), "y": np.array([1, 0, 0, 1])},
                "x",
                "y",
            ),
            [1, 0, 1, 1, 0, 0],
        )
