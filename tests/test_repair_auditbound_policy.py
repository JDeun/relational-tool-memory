import unittest

import numpy as np
import rtm_repair_auditbound_policy as p


class Conditional(unittest.TestCase):
    def test_weights(self):
        np.testing.assert_allclose(
            p.mix([0, 0.5, 1]),
            [[1, 0, 0, 0], [0.125, 0.375, 0.375, 0.125], [0, 0, 0, 1]],
        )

    def test_null(self):
        law = np.full((2, 4, 20), 0.05)
        policies, _, _ = p.train(law)
        np.testing.assert_allclose(law.reshape(8, 20) @ policies.T, 0.5)

    def test_all_copied(self):
        rows, law = p.bounds({"conditional": np.full((1, 2, 2), 0.5)})
        m, u, v = rows.T
        self.assertTrue((law[:, :, 3, (u != 0) | (v != 3 - m)] == 0).all())
