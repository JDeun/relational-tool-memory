import unittest

import numpy as np
import rtm_carry_online_budget_stream_information as study


class TestInformation(unittest.TestCase):
    def test_all_endpoint_combinations(self):
        grid = np.array([0.0, 0.01, 0.2, 0.5, 0.8, 0.99, 1.0])
        q, a, b = np.meshgrid(grid, grid, grid)
        gain, err = study.verify(q, a, b)
        self.assertLess(err, 1e-13)
        self.assertEqual(gain.max(), 0.25)
        np.testing.assert_array_equal(gain[a == b], 0.0)
        with self.assertRaises(ValueError):
            study.information(q, a, 1 + b)

    def test_error_probability_is_not_evidence_of_duration(self):
        values = np.array([[0.9, 0.1], [0.9, 0.7]])
        w, gain, _ = study.decisions(values, np.zeros_like(values), np.full(2, 0.5))
        np.testing.assert_array_equal(w[0], [0, 1])
        np.testing.assert_array_equal(w[4], [1, 0])
        self.assertGreater(gain[1], gain[0])
