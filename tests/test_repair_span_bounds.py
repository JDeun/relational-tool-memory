"""R6637. Enumerate shared activation decisions on small synthetic traces."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_span_bound import cap


def enumerate_gains(choices, ticket, edge, per_event):
    """Score high-risk hits, including fair ties and a common inactive answer."""
    keys = np.arange(ticket.size) if per_event else ticket.ravel()
    unique = sorted(set(keys))
    gains = []
    for bits in product((False, True), repeat=len(unique)):
        gate = dict(zip(unique, bits, strict=True))
        rewards = []
        for reader in choices:
            total = 0.0
            for i, (key, sign, mean) in enumerate(
                zip(keys, reader.flat, edge.flat, strict=True)
            ):
                if not gate[key]:
                    sign = 1 if i % 2 else -1
                p0 = (1 + mean) / 2
                hit = p0 if sign > 0 else 1 - p0 if sign < 0 else 0.5
                total += 0.8275 * hit + 0.4 * (1 - hit)
            rewards.append(total / ticket.size)
        gains.append([rewards[0] - r for r in rewards])
    return np.array(gains)


class SpanBoundTest(unittest.TestCase):
    def test_ticket_and_event_optima_and_best_competitor(self):
        ticket = np.array([[47, 6, 0], [6, 47, 6]])
        edge = np.array([[1.0, -0.8, 0.25], [-0.5, -1.0, 0.0]])
        choices = np.array(
            [
                [[1, 0, -1], [1, 1, -1]],
                [[-1, 1, 1], [0, -1, 0]],
                [[0, -1, -1], [1, 1, 1]],
                [[1, 1, 0], [-1, 0, -1]],
            ],
            dtype=np.int8,
        )
        bounds, contributions = cap(choices, ticket, edge)
        self.assertEqual(bounds.shape, (4, 2))
        self.assertEqual(contributions.shape, (4, 48))
        for column in (0, 1):
            all_gains = enumerate_gains(choices, ticket, edge, per_event=bool(column))
            np.testing.assert_allclose(
                bounds[:, column], all_gains.max(0), rtol=0, atol=1e-14
            )
            for opponents in ([1, 2], [1, 2, 3]):
                shared = all_gains[:, opponents].min(1).max()
                self.assertLessEqual(shared, bounds[opponents, column].min() + 1e-14)
        self.assertGreater(bounds[1, 1], bounds[1, 0])
        # A shared decision for ticket 47 cancels its opposite contributions.
        np.testing.assert_allclose(contributions[1, 47], 0, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(
            contributions[:, ~np.isin(np.arange(48), ticket)], 0
        )
        for k in np.unique(ticket):
            restricted = np.where(ticket == k, edge, 0)
            always = enumerate_gains(choices, ticket, restricted, False)[-1]
            np.testing.assert_allclose(contributions[:, k], always, rtol=0, atol=1e-14)
        self.assertLess(contributions[1, 0], 0)

    def test_separate_opponent_oracles_can_be_strictly_loose(self):
        # For any shared gate the two gaps sum to zero. Each separate oracle
        # can instead activate only when its own opponent is wrong.
        choices = np.array([[[0, 0]], [[-1, 1]], [[1, -1]]], dtype=np.int8)
        ticket = np.array([[4, 19]])
        edge = np.ones((1, 2))
        bounds, _ = cap(choices, ticket, edge)
        for column in (0, 1):
            gains = enumerate_gains(choices, ticket, edge, per_event=bool(column))
            attainable = gains[:, 1:].min(1).max()
            relaxed = bounds[1:, column].min()
            self.assertAlmostEqual(attainable, 0)
            self.assertAlmostEqual(relaxed, (0.8275 - 0.4) / 4)
            self.assertGreater(relaxed, attainable)

    def test_only_text_bound_is_loose_without_ties(self):
        # Each text has a winning and a losing event for the primary. Each
        # competitor agrees on a different event within that same text.
        choices = np.array(
            [[[1, -1], [1, -1]], [[-1, -1], [1, 1]], [[1, 1], [-1, -1]]],
            dtype=np.int8,
        )
        ticket = np.array([[4, 4], [19, 19]])
        edge = np.ones((2, 2))
        bounds, _ = cap(choices, ticket, edge)
        text = enumerate_gains(choices, ticket, edge, False)[:, 1:].min(1).max()
        event = enumerate_gains(choices, ticket, edge, True)[:, 1:].min(1).max()
        self.assertAlmostEqual(text, 0)
        self.assertGreater(bounds[1:, 0].min(), text)
        self.assertAlmostEqual(event, (0.8275 - 0.4) / 4)
        self.assertAlmostEqual(bounds[1:, 1].min(), event)

    def test_shape_mismatch(self):
        choices = np.zeros((2, 2, 3), dtype=np.int8)
        ticket = np.zeros((2, 3), dtype=int)
        with self.assertRaises(ValueError):
            cap(choices, ticket.T, np.zeros_like(ticket.T, float))
        with self.assertRaises(ValueError):
            cap(choices, ticket, np.ones((2, 1)))
