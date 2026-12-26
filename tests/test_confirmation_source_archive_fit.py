import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_archive_fit as s


class ArchiveTest(unittest.TestCase):
    def test_state_count_features(self):
        states = s.grid()
        self.assertEqual(len(np.unique(states, axis=0)), 20349)
        np.testing.assert_array_equal(
            s.features(np.array([[7, 4, 3, 5, 1]])) * 16, [[7, 3, 1, 1, 4]]
        )
        with self.assertRaises(ValueError):
            s.features(np.array([[2, 3, 1, 2, 1]]))

    def test_short_archive(self):
        worlds = np.array([[0.5, 0.15, 0.1, 0.25], [0.25, 0.2, 0.05, 0.5]])
        states = s.grid(2)
        mass, prob = s.population(states, worlds, 2)
        lookup = {tuple(u): i for i, u in enumerate(states)}
        np.testing.assert_allclose(prob[lookup[1, 0, 0, 0, 0]], worlds.mean(0))
        i = lookup[1, 1, 1, 0, 0]
        np.testing.assert_allclose(
            prob[i], np.average(worlds, axis=0, weights=[2.0, 1.0])
        )
        # The mismatch can be the first or second observation.
        event = sum(
            row[j] * row[k]
            for row in worlds
            for j, k in ((2, 0), (0, 2), (2, 3), (3, 2))
        ) / (len(worlds) * 4)
        np.testing.assert_allclose(mass[i].sum(), event)
        np.testing.assert_allclose(mass.sum(), 1.0)

    def test_both_endpoints(self):
        states = s.grid(2)
        w = np.array([[0.25, 0.25, 0.25, 0.25]])
        _, posterior = s.population(states, w, 2)
        counts = np.array([[0, 0, 1, 1]])
        np.testing.assert_array_equal(
            s.endpoints(states, posterior, counts, w, w), [0, 0]
        )
        with self.assertRaises(AssertionError):
            s.endpoints(states, posterior, counts, w, w + 0.05)
