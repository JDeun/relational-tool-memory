import unittest

import numpy as np
import rtm_repair_memodisagree_score as s


class TestScore(unittest.TestCase):
    def test_conditional(self):
        route = np.zeros((32, 4), bool)
        route[::4] = True
        votes = np.zeros((2, 32, 8, 4, 7), np.int8)
        votes[..., 0] = s.signs().reshape(32, 8, 4)
        votes[..., 3] = votes[..., 0]
        votes[:, ::4, :, :, :] = 0
        y = s.evaluate({"route": route, "vote": votes, "double": route})
        self.assertEqual(y["usage"], 0.25)
        np.testing.assert_array_equal(y["conditional"][:, :, 0], [[1.0, 0.5]] * 2)
        np.testing.assert_array_equal(y["expected"][:, 7], 0.25 * 0.875 + 0.75 * 0.5)
        self.assertFalse(y["passed"].all())

    def test_constant(self):
        votes = np.zeros((2, 32, 8, 4, 7), np.int8)
        for u in (0, 1):
            mask = np.full((32, 4), u, dtype=bool)
            y = s.evaluate({"route": mask, "vote": votes, "double": mask})
            np.testing.assert_array_equal(y["expected"], 0.5)
            np.testing.assert_array_equal(y["conditional"][:, 1 - u], 0)
            self.assertEqual(y["jointP"], 1.0)
