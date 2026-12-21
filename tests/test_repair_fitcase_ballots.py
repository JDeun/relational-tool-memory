"""R7293. Compare independent replay to synthetic, spliced R7288 displays."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_queryfit_policy as previous
from rtm_repair_fitcase_ballots import verify


def _fixture():
    rng = np.random.default_rng(7293)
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
        "bank": rng.normal(size=(64, 3, 8)).astype(np.float32),
        "axis": np.eye(8)[0],
        "logits": rng.normal(size=(23, 128, 2, 2)).astype(np.float32),
    }
    # The first request has tied physical margins in every condition.
    raw["logits"][:, 0] = 0
    raw["logits"][:, 0, 0, 0] = 5e-13
    state = rng.integers(4, size=(17, 4, 2, 2, 2, 16), dtype=np.int8)
    actions = rng.integers(4, size=(2, 544, 128, 2), dtype=np.int8)

    # Reuse the prior single-stage policy with the second display rotated
    # by zero to three actions. This covers all sixteen pairs of actions.
    traces = previous.read(data, raw["hidden"], raw["bank"], raw["axis"])
    tables = []
    for shift in range(4):

        def rotate(array, shift=shift):
            x = array.copy()
            x[5:21, :, 1] = np.roll(array[5:21, :, 1], -4 * shift, axis=0)
            return x

        changed = {k: rotate(traces[k]) for k in ("case", "evidence", "midDot")}
        with patch.object(previous, "read", return_value={**traces, **changed}):
            tables.append(previous.bank(data, {**raw, "logits": rotate(raw["logits"])}))
    lookup = np.stack(tables)
    stages = state.reshape(-1, 16)[:, slot] + 5

    def expected(pair, column):
        a, b = pair.transpose(2, 0, 1)
        return lookup[(b - a) % 4, stages + 4 * a, np.arange(128), column]

    return (
        data,
        raw,
        state,
        actions,
        expected(actions[0], 0),
        expected(actions[1], slice(None)),
    )


class FitCaseBallots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _fixture()

    def test_mixed_displays_and_hidden_outcomes(self):
        data, raw, state, actions, small, votes = self.fixture
        verify(*self.fixture)
        self.assertFalse(votes[:, 0, 0].any())
        self.assertFalse(small[:, 0].any())
        self.assertTrue((small != votes[..., 0]).any())
        hidden = np.column_stack((data["index"], np.full(128, -999)))
        verify({**data, "index": hidden}, raw, state, actions, small, votes)

    def test_one_changed_ballot_per_family(self):
        *args, small, votes = self.fixture
        bad = small.copy()
        bad[-1, -1] = 1 if bad[-1, -1] != 1 else 0
        with self.assertRaises(ValueError):
            verify(*args, bad, votes)
        for i in (0, 81, 162, 243, 244):
            bad = votes.copy()
            bad[-1, -1, i] = 1 if bad[-1, -1, i] != 1 else 0
            with self.subTest(column=i), self.assertRaises(ValueError):
                verify(*args, small, bad)

    def test_switched_displays_and_incorrect_state(self):
        data, raw, state, actions, small, votes = self.fixture
        for mode in (0, 1):
            swapped = actions.copy()
            swapped[mode] = actions[mode, ..., ::-1]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                verify(data, raw, state, swapped, small, votes)
        with self.assertRaises(ValueError):
            verify(data, raw, (state + 1) % 4, actions, small, votes)

    def test_invalid_arrays_and_corrupted_logit(self):
        data, raw, state, actions, small, votes = self.fixture
        with self.assertRaises(ValueError):
            verify(data, raw, state, actions + 1, small, votes)
        with self.assertRaises(ValueError):
            verify(data, raw, state, actions, small, votes[..., :-1])
        with self.assertRaises(ValueError):
            verify(data, raw, state, actions, small.astype(float), votes)
        logits = raw["logits"].copy()
        logits[5:21, 0, 1, 0] = 1
        with self.assertRaises(ValueError):
            verify(data, {**raw, "logits": logits}, state, actions, small, votes)
