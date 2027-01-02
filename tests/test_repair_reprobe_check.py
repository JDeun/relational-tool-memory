"""Exact synthetic decision trees and reader routing for R7152."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
from rtm_repair_reprobe_check import _plan, reconstruct


def _tree(n, v, reply, repeat, persistent):
    """Count errors with q=n/15. Minimize over the four possible edit pairs."""
    signs = list(product((1, -1), repeat=2))
    risk = 0
    best = []
    for observed in (1, -1):
        losses = []
        for edit in signs:
            loss = 0
            for h in signs:
                first_wrong = h[v] != reply
                next_wrong = h[v if repeat else 1 - v] != observed
                prior = (7 if h == (1, 1) else 1) * (n if h[0] == h[1] else 15 - n)
                a = 1 if first_wrong else 4
                b = 1 if next_wrong else 4
                # Both alternatives have the same denominator (50).
                joint = a * (
                    b + 5 * (first_wrong == next_wrong) if persistent else 2 * b
                )
                loss += (
                    prior * joint * sum(x != y for x, y in zip(edit, h, strict=True))
                )
            losses.append(loss)
        risk += min(losses)
        # Positive coordinates come first, so tied edits keep their label.
        best.append(signs[losses.index(min(losses))])
    return risk, best


class Reprobe(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(715209)
        slot = rng.permutation(np.repeat(np.arange(16), 8))
        self.index = np.column_stack([slot // 2, slot % 2, rng.integers(2, size=128)])
        self.past = {"q": rng.uniform(size=(4, 16))}
        votes = rng.integers(-1, 2, (2, 55, 128), dtype=np.int8)
        self.fixed = {
            "readers": rng.normal(size=(6, 12, 128)),
            "damaged": rng.integers(-1, 2, (2, 6, 5, 128), dtype=np.int8),
            "extra": rng.integers(-1, 2, (2, 2, 128), dtype=np.int8),
            "signal": rng.uniform(-1, 1, (8, 128)),
            "choice": votes,
            "values": votes.astype(float),
            "residual": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
            "late": rng.integers(-1, 2, (2, 8, 128), dtype=np.int8),
        }

    def test_exact_bayes_risk_and_edits(self):
        for v, response in product((0, 1), (1, -1)):
            selector, edits = _plan(np.arange(16) / 15, v, response)
            for n in range(16):
                other, plan = _tree(n, v, response, False, False)
                np.testing.assert_array_equal(edits[:, 4, n], plan)
                for j in range(2):
                    cost, repeat = _tree(n, v, response, True, bool(j))
                    self.assertEqual(selector[7 + j, n], int(other <= cost))
                    np.testing.assert_array_equal(edits[:, 2 + j, n], repeat)
                    np.testing.assert_array_equal(
                        edits[:, 7 + j, n], plan if other <= cost else repeat
                    )
            # With certain relative orientation, repeat and other are equally
            # informative under independent noise.
            np.testing.assert_array_equal(selector[7, [0, 15]], 1)

    def test_thresholds_and_independence_of_flat_prior(self):
        q = np.array([0.5, 0.5 - 1e-12, 0.5 - 1e-11, 0.0, 1.0])
        early, plan = _plan(q, 0, -1)
        np.testing.assert_array_equal(plan[0, 1, :, 0], [1, 1, -1, -1, 1])
        np.testing.assert_array_equal(early[7:, 0], [0, 1])
        np.testing.assert_array_equal(plan[0, :2], plan[1, :2])
        for i in range(len(q)):
            np.testing.assert_array_equal(plan[:, 6, i], plan[:, 4, 0])

    def test_shapes_signs_and_unchanged_first_check(self):
        second, state, vote = reconstruct(self.past, self.fixed, self.index)
        for arr, shape in (
            (second, (4, 2, 2, 9, 16)),
            (state, (4, 2, 2, 2, 9, 16)),
            (vote, (2, 4, 2, 2, 2, 9, 25, 128)),
        ):
            self.assertEqual(arr.shape, shape)
            self.assertEqual(arr.dtype, np.int8)
        np.testing.assert_array_equal(second[..., :2, :], -1)
        np.testing.assert_array_equal(second[..., 2:4, :], 0)
        np.testing.assert_array_equal(second[..., 4:7, :], 1)
        np.testing.assert_array_equal(state[:, :, :, 0, :2], state[:, :, :, 1, :2])
        labels = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
        for w, v, b, e in np.ndindex(4, 2, 2, 2):
            np.testing.assert_array_equal(state[w, v, b, e, 0], w)
            direct = [1 - 2 * e] * 2
            direct[v] = 1 - 2 * b
            np.testing.assert_array_equal(
                state[w, v, b, e, 5], labels.index(tuple(direct))
            )
            # Closed-form first-only posterior in checked then unchecked order.
            a, c = (4, 1) if labels[w][v] * (1 - 2 * b) == 1 else (1, 4)
            for k, q in enumerate(self.past["q"][w]):
                den = a * (1 + 6 * q) + c
                p = (a * (1 + 6 * q) / den, (7 * a * q + c * (1 - q)) / den)
                final = tuple(
                    labels[w][i] * (1 if p[i ^ v] >= 0.5 else -1) for i in (0, 1)
                )
                self.assertEqual(state[w, v, b, e, 1, k], labels.index(final))

    def test_followup_bank_and_no_truth_or_live_leakage(self):
        s, states, d = reconstruct(self.past, self.fixed, self.index)
        for i, (g, lang, _) in enumerate(self.index):
            state = states[..., 2 * g + lang]
            for reader, table in (
                (0, self.fixed["damaged"][:, :, 0]),
                (18, np.broadcast_to(np.sign(self.fixed["signal"]), (2, 8, 128))),
                (23, self.fixed["residual"]),
                (24, self.fixed["late"]),
            ):
                np.testing.assert_array_equal(
                    d[..., reader, i], table[:, :, i][:, state]
                )
        self.index[:, 2] = 99
        self.past.update(live=np.ones(3), decision=np.full(3, -1))
        for index in (self.index, self.index[:, :2]):
            actual = reconstruct(self.past, self.fixed, index)
            for a, b in zip(actual, (s, states, d), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_reject_invalid_inputs(self):
        for record, name, bad in (
            (self.past, "q", np.zeros((16, 4))),
            (self.past, "q", np.full((4, 16), np.nan)),
            (self.past, "q", np.full((4, 16), 1.01)),
            (self.fixed, "late", np.full((2, 8, 128), 2)),
            (self.fixed, "residual", np.zeros((2, 128, 8))),
        ):
            with patch.dict(record, {name: bad}), self.assertRaises(ValueError):
                reconstruct(self.past, self.fixed, self.index)
        with self.assertRaises(ValueError):
            reconstruct(self.past, self.fixed, np.zeros_like(self.index))
