import unittest

import numpy as np
import rtm_repair_memodaydory_dusksparrow as d


class Repairs(unittest.TestCase):
    def test_do(self):
        self.assertEqual(
            d.response(np.array([1, 2, 0]), np.array([0, 2, 2])).tolist(),
            [False, True, False],
        )

    def test_questions(self):
        x = d.inputs()
        self.assertEqual(tuple(x.shape), (192, 9, 8))
        np.testing.assert_allclose(x[:3, -1, 4:7], np.eye(3))
        self.assertTrue(np.array_equal(x[0, :6], x[2, :6]))

    def test_none(self):
        mass = d.m.density((0, 0, 0, 0))
        a = np.zeros((64, 3), dtype=bool)
        np.testing.assert_allclose(d.assess(mass, a, a), [2 / 3, 1 / 3, 0, 0])
