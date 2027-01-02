"""Cluster-level sensitivity and diagnostic decomposition checks."""

import unittest

import numpy as np
import rtm_repair_reweight_check as check
import rtm_repair_reweight_proof as proof


class TestReweightPairs(unittest.TestCase):
    def test_multiplicity_distribution(self):
        tools = np.array(
            [[0.1, 0.1, 0.0, -0.01, 0.2, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        )
        stats = check.cluster.sensitivity(tools)
        np.testing.assert_allclose(
            stats["bounds"], check.quantiles(tools), rtol=0, atol=1e-13
        )
        np.testing.assert_array_equal(stats["wins"], [3, 0])
        np.testing.assert_allclose(stats["omit"].mean(-1), tools.mean(-1))

    def test_unobserved_states_not_revealed_in_upper_limit(self):
        # Two directions of equal mass must cancel before taking absolute values.
        cells = np.array([[[[[0.4, 0.4], [0.1, 0.1]]]]])
        pick = np.ones((1, 1, 1))
        ids = np.zeros((1, 1, 1, 2), int)
        mass = proof.opposite.compress(cells, pick, ids, 1)
        np.testing.assert_allclose(mass, [[1], [0], [0]])

    def test_equal_opposite_and_tied_choices(self):
        # One certain direction. Correct, identical, reversed, both tied.
        p = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
        choices = np.array([[1], [-1], [1], [1], [-1], [1], [0], [0]])
        mass = np.ones((3, 1))
        limit, same, value, lost, wrong = proof.opposite.decompose(choices, p, mass)
        direct, swapped = proof.outcomes(choices, p, mass)
        self.assertAlmostEqual(limit, 0.8275)
        np.testing.assert_allclose(same, [0, 1, 0, 0.5])
        np.testing.assert_allclose(value, [0.8275, 0.61375, 0.4, 0.61375])
        np.testing.assert_allclose(lost, [0, 0.21375, 0, 0.106875])
        np.testing.assert_allclose(wrong, [0, 0, 0.4275, 0.106875])
        np.testing.assert_allclose(value, direct)
        np.testing.assert_allclose(wrong, swapped)

    def test_order_is_not_single_ticket_accuracy(self):
        p = np.array([[0, 1], [2, 3]])
        result = proof.rank.compare(np.array([4.0, 3.0, 1.0, 1.0]), p)
        np.testing.assert_allclose(result, [[0.5, 1, 1], [0.5, 1, 0.5]])
