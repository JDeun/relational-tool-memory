"""R7428. Synthetic audit pools, position weights and copy extremes."""

import math
import unittest
from fractions import Fraction as F
from unittest.mock import patch

import numpy as np
from rtm_repair_auditbound_check import _paths, _selection, reference


class AuditBoundCheck(unittest.TestCase):
    def test_priority_shortages_for_four_sites(self):
        selected = _selection(4, F(1, 2))
        np.testing.assert_array_equal(16 * selected, [[1, 4, 6, 5], [1, 4, 10, 1]])
        with self.assertRaises(ValueError):
            _selection(2, F(1, 2))

    def test_all_positions_copied(self):
        for m in range(4):
            law = _paths(m, 3, (F(1, 5), F(3, 4)))
            self.assertEqual(law[0, 3 - m], 1)
            self.assertEqual(np.count_nonzero(law), 1)

    def test_conditional_uniform_positions(self):
        # Two conflicts followed by one agreement. Independent answers
        # always favor H in conflicts and oppose it on the agreement.
        for copied in (1, 2):
            law = _paths(2, copied, (F(0), F(1)))
            self.assertEqual(law[2 - copied, 0], F(3 - copied, 3))
            self.assertEqual(law[3 - copied, 1], F(copied, 3))

    def test_recombination_recovers_independent_copy_trials(self):
        rates = F(2, 3), F(3, 4)
        copy = F(1, 3)
        agreement = copy + (1 - copy) * rates[0]
        conflict = (1 - copy) * rates[1]
        for m in range(4):
            mixed = sum(
                math.comb(3, j) * copy**j * (1 - copy) ** (3 - j) * _paths(m, j, rates)
                for j in range(4)
            )
            for u, v in np.ndindex(mixed.shape):
                a = math.comb(m, u) * conflict**u * (1 - conflict) ** (m - u)
                b = math.comb(3 - m, v) * agreement**v * (1 - agreement) ** (3 - m - v)
                self.assertEqual(mixed[u, v], a * b)

    @patch("rtm_repair_auditbound_check._channel", return_value=(F(1, 2), (F(0), F(1))))
    def test_synthetic_layout(self, channel):
        states, law = reference()
        self.assertEqual(states.shape, (20, 3))
        self.assertEqual(law.shape, (2, 2, 4, 20))
        self.assertEqual(law.dtype, np.float64)
        self.assertEqual(channel.call_count, 2)
        np.testing.assert_allclose(law.sum(-1), 1)
        for i, (m, u, v) in enumerate(states):
            if u != m or v != 0:
                np.testing.assert_array_equal(law[:, :, 0, i], 0)
            if u != 0 or v != 3 - m:
                np.testing.assert_array_equal(law[:, :, 3, i], 0)
