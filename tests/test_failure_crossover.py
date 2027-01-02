import unittest

import numpy as np
from failure_crossover import crossover, decompose


class CrossoverTest(unittest.TestCase):
    def test_no_free_information(self):
        law = np.zeros((2, 3, 2, 2))
        law[:, 0, 1, 0] = 0.75
        law[:, 1, 0, 1] = 0.25
        replies = np.array([[1, 0], [0, 1]])
        truth = np.array([0, 1])
        n = np.ones(2)
        reader = law[:, [1, 0, 2]]
        stop = crossover(law, reader, n, np.ones((2, 2)), replies, truth, law)
        np.testing.assert_array_equal(stop["both"], [0, 1])
        np.testing.assert_array_equal(stop["calls"], [0, 0])
        np.testing.assert_allclose(stop["expected"], 0.25)
        probe = crossover(
            law, reader, n, np.array([[0.125, 1]] * 2), replies, truth, law
        )
        np.testing.assert_array_equal(probe["calls"], [1, 1])
        np.testing.assert_array_equal(probe["both"], [0, 0])
        np.testing.assert_allclose(probe["expected"], -0.125)

    def test_interaction(self):
        rows = {
            k: dict.fromkeys(("net", "both", "expected"), v)
            for k, v in zip(("dd", "md", "dm", "mm"), (0, 2, 1, 5), strict=True)
        }
        self.assertEqual(
            decompose(rows)["both"], {"selection": 3.0, "reader": 2.0, "total": 5}
        )
