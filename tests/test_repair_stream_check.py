"""Synthetic recurrence and policy cross-checks for observed memory reliability."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_stream_check import expected, mass


def _forward(history, world):
    state = np.array([0.5, 0.5])
    for t, report in enumerate(history, start=1):
        state *= [0.2, 0.8] if report else [0.8, 0.2]
        switch = (0.0, 0.12, float(t == 4))[world]
        state = state * (1 - switch) + state[::-1] * switch
    return state @ np.array([[0.8, 0.2], [0.2, 0.8]])


class TestRepairStreamCheck(unittest.TestCase):
    def setUp(self):
        self.h = np.array(list(product((0, 1), repeat=6)))
        self.links = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
        self.topic = np.array([0, 1, 1])

    def test_enumeration_matches_sequential_update(self):
        law = mass(self.h)
        self.assertEqual(law.shape, (3, 64, 2))
        self.assertEqual(law.dtype, np.float64)
        np.testing.assert_allclose(law.sum(axis=1), 0.5, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(law, law[:, ::-1, ::-1])
        reference = np.array([[_forward(row, w) for row in self.h] for w in range(3)])
        np.testing.assert_allclose(law, reference, rtol=0, atol=1e-15)
        ids = [20, 9, 9, 40]
        np.testing.assert_array_equal(mass(self.h[ids]), law[:, ids])

    def test_switch_time_includes_transition_before_next_report(self):
        law = mass(self.h)
        for t in range(6):
            same = self.h[:, t, None] == np.arange(2)
            agreement = (law * same).sum(axis=(1, 2))
            target = [0.68, 0.5 + 0.18 * 0.76 ** (6 - t), 0.32 if t < 4 else 0.68]
            np.testing.assert_allclose(agreement, target, rtol=0, atol=1e-15)

    def test_all_choices_integrate_over_unconditional_histories(self):
        law = mass(self.h)
        choices = np.random.default_rng(12).integers(2, size=(2, 3, 3, 4, 64))
        value = expected(self.topic, self.links, choices, law)
        self.assertEqual(value.shape, (2, 3, 3, 4, 3))
        reference = np.zeros_like(value)
        for i, j, note, link, world in np.ndindex(reference.shape):
            for row, winner in np.ndindex(64, 2):
                risky = (self.topic[note] + self.links[link, 1 - winner]) % 2
                hit = choices[i, j, note, link, row] == risky
                reference[i, j, note, link, world] += law[world, row, winner] * (
                    0.875 if hit else 0.5
                )
        np.testing.assert_allclose(value, reference, rtol=0, atol=2e-15)

    def test_winner_one_points_to_episode(self):
        law = np.zeros((3, 64, 2))
        law[0, 0, 1] = law[1, 0, 0] = law[2, 63, 1] = 1
        choices = np.zeros((3, 4, 64), dtype=bool)
        choices[:, :, 63] = True
        x = expected(self.topic, self.links, choices, law)
        np.testing.assert_array_equal(x[0, 0], [0.875, 0.5, 0.5])
        np.testing.assert_array_equal(x[1, 0], [0.5, 0.875, 0.875])
        np.testing.assert_array_equal(x[0, 3], [0.875, 0.875, 0.5])

    def test_invalid_inputs(self):
        for histories in (self.h[:, :5], self.h + 1, np.full((1, 6), np.nan)):
            with self.assertRaises(ValueError):
                mass(histories)
        choice = np.zeros((3, 4, 64))
        law = mass(self.h)
        for bad in (law * 2, law[:, :-1], -law, np.full_like(law, np.nan)):
            with self.assertRaises(ValueError):
                expected(self.topic, self.links, choice, bad)
        with self.assertRaises(ValueError):
            expected(self.topic, self.links, choice + 2, law)
        with self.assertRaises(ValueError):
            expected(self.topic, self.links, choice[..., :60], law)
        with self.assertRaises(ValueError):
            expected(self.topic, self.links[[0, 1, 1, 3]], choice, law)
