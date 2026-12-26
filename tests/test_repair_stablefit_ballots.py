"""Check spliced stage pairs and enumerate the diagnostic upper bound."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_grounded_policy as original
from rtm_repair_stablefit_ballots import upper, verify


def _fixture():
    rng = np.random.default_rng(7308)
    slot = rng.permutation(np.repeat(np.arange(16), 8))
    data = {
        "index": np.column_stack((slot // 2, slot % 2)),
        "historyIndex": np.array(list(np.ndindex(8, 2, 2, 2))),
        "order": rng.permuted(4 * slot[:, None] + np.arange(4), axis=1),
        "receipt": np.tile([1, 1, -1, -1], 16),
        "gram": np.tile(np.eye(4), (16, 4, 1, 1)),
        "cross": rng.uniform(-0.4, 0.4, (128, 4, 4)),
        "beta": rng.normal(size=20),
    }
    raw = {
        "hidden": rng.normal(size=(128, 2, 5, 8)).astype(np.float32),
        "reader": rng.normal(size=8),
        "logits": rng.normal(size=(23, 128, 2, 2)).astype(np.float32),
    }
    raw["logits"][:, 0] = 0
    raw["logits"][:, 0, 0, 0] = 5e-13
    state = rng.integers(4, size=(17, 4, 2, 2, 2, 16), dtype=np.int8)
    actions = rng.integers(2, size=(2, 544, 128, 2), dtype=np.int8)

    # Ask the single-stage reader to process a synthetic combined display.
    # Splice in the unmodified output and clear the learned signals only
    # on the display where the middle update was bypassed.
    traces = original.read(data, raw["hidden"], raw["reader"])
    expected = np.empty((2, 2, 4, 128, 245), dtype=np.int8)
    for pair in product(range(2), repeat=2):
        masked = {k: v.copy() for k, v in traces.items()}
        logits = raw["logits"].copy()
        for display, active in enumerate(pair):
            if not active:
                logits[9:13, :, display] = logits[5:9, :, display]
                for name in ("learned", "extra"):
                    masked[name][9:13, :, display] = 0
        with patch.object(original, "read", return_value=masked):
            expected[pair] = original.bank(data, {**raw, "logits": logits})[9:13]
    a, b = actions.transpose(3, 0, 1, 2)
    orientation = state.reshape(544, 16)[:, slot]
    small = expected[a[0], b[0], orientation, np.arange(128), 0]
    votes = expected[a[1], b[1], orientation, np.arange(128)]
    return data, raw, state, actions, small, votes


class Ballots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _fixture()

    def test_two_actions_without_answer_access(self):
        data, raw, state, actions, small, votes = self.fixture
        verify(*self.fixture)
        self.assertFalse(votes[:, 0, 0].any())
        self.assertTrue((votes[..., 0] != small).any())
        hidden = np.column_stack((data["index"], np.full(128, -99)))
        verify(
            {**data, "index": hidden}, raw, state, actions.astype(bool), small, votes
        )

    def test_changed_vote_or_grid(self):
        *args, small, votes = self.fixture
        damaged = small.copy()
        damaged[-1, -1] += 1
        with self.assertRaises(ValueError):
            verify(*args, damaged, votes)
        for column in (0, 81, 162, 243, 244):
            bad = votes.copy()
            bad[-1, -1, column] += 1
            with self.subTest(column=column), self.assertRaises(ValueError):
                verify(*args, small, bad)

    def test_invalid_orientation_or_stage(self):
        data, raw, state, actions, small, votes = self.fixture
        for wrong in (actions + 1, actions[..., ::-1], actions[::-1]):
            with self.assertRaises(ValueError):
                verify(data, raw, state, wrong, small, votes)
        with self.assertRaises(ValueError):
            verify(data, raw, (state + 1) % 4, actions, small, votes)
        with self.assertRaises(ValueError):
            verify(data, raw, state, actions, small, votes[..., :-1])

    def test_upper_by_explicit_enumeration(self):
        data, raw, *_ = self.fixture
        answers = np.arange(128) % 2
        index = np.column_stack((data["index"], answers)).astype(np.uint8)
        margin = raw["logits"].astype(float) @ np.array([1, -1])
        candidates = []
        for first, second in product((5, 9), repeat=2):
            value = margin[first : first + 4, :, 0] - margin[second : second + 4, :, 1]
            credit = np.where(abs(value) <= 1e-12, 0.5, (value < 0) == answers)
            candidates.append(credit)
        bound = upper(raw, index)
        np.testing.assert_array_equal(bound, np.max(candidates, axis=0))
        np.testing.assert_array_equal(np.unique(bound), [0, 0.5, 1])
        self.assertEqual(bound.dtype, np.float64)
        with self.assertRaises(ValueError):
            upper(raw, data["index"])
        index[0, 2] = 3
        with self.assertRaises(ValueError):
            upper(raw, index)
