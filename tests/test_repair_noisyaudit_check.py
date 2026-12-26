import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_noisyaudit_check as audit


def _execute(group, side, text):
    return f"{group}-{side}-{text}"


def _fixture():
    h = np.array(list(np.ndindex(8, 2, 2, 2)))
    slot = np.tile(np.arange(16), 8)
    archive = []
    for g, lang, side, v in h:
        x = f"old{lang}-{v}"
        archive.append((x, _execute(g, side, x)))
    pairs = [(str(i), _execute(k // 2, k % 2, str(i))) for i, k in enumerate(slot)]
    basis = np.array([[1, 1, -1, -1], [1, -1, -1, 1], [0, 0, 0, 0]])[np.arange(16) % 3]
    gram = basis[:, :, None] * basis[:, None, :]
    data = {
        "historyIndex": h,
        "index": np.column_stack([slot // 2, slot % 2, np.full(128, -1)]),
        "historyExample": np.array(archive),
        "example": np.array(pairs),
        "order": slot[:, None] * 4 + np.arange(4),
        "receipt": 1 - 2 * h[:, 2],
        "gram": np.repeat(gram[:, None], 4, axis=1),
    }
    rng = np.random.default_rng(112)
    values = rng.normal(size=(2, 32, 128))
    values[:, 0, 0] = 1e-12
    readers = rng.normal(size=(6, 12, 128))
    readers[:, 0] = 1e-12
    readers[:, 1] = -1e-12
    readers[:4, -1] = 0.84
    for w in range(4):
        readers[w, -1, 16 * w : 16 * (w + 2)] = -0.13
    fixed = {
        "values": values,
        "choice": np.where(abs(values) > 1e-12, np.sign(values), 0),
        "readers": readers,
        "damaged": rng.integers(-1, 2, size=(2, 6, 5, 128)),
        "extra": rng.integers(-1, 2, size=(2, 2, 128)),
    }
    return data, fixed


def _run(data, fixed, execute=_execute):
    with patch.dict(
        "sys.modules", {"rtm_repair_farbank_tools": SimpleNamespace(execute=execute)}
    ):
        return audit.rebuild(data, fixed)


class VerifyNoisyAudit(unittest.TestCase):
    def setUp(self):
        self.data, self.fixed = _fixture()

    def test_exact_posterior_actions(self):
        # With r=-1, C=0 puts the checked side at exactly 80/160. With
        # r=+1, C<=-4 puts the unchecked side at 74/148. Retain these ties.
        for c in range(-16, 17):
            for r in (-1, 1):
                hard = (-1, 1) if c < 0 and r < 0 else (1, 1)
                if c <= -4:
                    select = (0, 1) if r < 0 else (1, 0)
                else:
                    select = (0, 0) if r < 0 else (1, 1)
                self.assertEqual(audit._posterior(c, 0, r), (hard, select))
                self.assertEqual(audit._posterior(c, 1, r), (hard[::-1], select[::-1]))

    def test_transitions_and_masks(self):
        c, state, live, votes = _run(self.data, self.fixed)
        self.assertEqual(state.shape, (4, 2, 2, 8, 16))
        self.assertEqual(live.shape, (4, 2, 2, 8, 128))
        self.assertEqual(live.dtype, np.bool_)
        self.assertEqual(votes.shape, (2, 4, 2, 2, 8, 18, 128))
        self.assertEqual(votes.dtype, np.int8)
        self.assertEqual(set(state.flat), set(range(9)))
        np.testing.assert_array_equal(c[0], [16, -16, 0] * 5 + [16])
        np.testing.assert_array_equal(c[2], -c[0])
        np.testing.assert_array_equal(state[0, :, 1, 3, 0], [7, 6])
        np.testing.assert_array_equal(state[0, :, 0, 3, 0], [5, 4])
        np.testing.assert_array_equal(state[0, :, 1, 7, 0], [8, 8])
        np.testing.assert_array_equal(state[1, :, 0, 7, 0], [8, 8])
        np.testing.assert_array_equal(state[2, :, 0, 4, 0], [0, 0])
        np.testing.assert_array_equal(state[2, :, 1, 4, 0], [1, 1])
        np.testing.assert_array_equal(state[0, :, 1, 4, 2], [7, 6])
        self.assertFalse(live[:, :, :, [0, 2, 3, 4, 6, 7]].any())
        for w, k in np.ndindex(4, 16):
            i = 16 * w + k
            self.assertTrue(live[w, :, :, 1, i].all())
            self.assertFalse(live[w, :, :, 1, i + 16].any())
            np.testing.assert_array_equal(live[w, :, :, 5, i], c[w, k] > 0)
            np.testing.assert_array_equal(votes[:, w, :, 0, 1, :, i], 1 - 2 * (k % 2))
            np.testing.assert_array_equal(votes[:, w, :, 1, 1, :, i], 2 * (k % 2) - 1)

    def test_all_nonlive_readers(self):
        _, state, live, decision = _run(self.data, self.fixed)
        blank = self.fixed["choice"][:, 0]
        raw = self.fixed["values"][:, 0]
        for s in range(9):
            expected = np.repeat(blank[:, None], 18, axis=1)
            if s != 8:
                if s < 6:
                    expected[:, 0] = self.fixed["damaged"][:, s, 0]
                    direct = self.fixed["readers"][s]
                else:
                    expected[:, 0] = self.fixed["extra"][:, s - 6]
                    direct = -self.fixed["readers"][s - 2]
                expected[:, 1:13] = np.where(abs(direct) > 1e-12, np.sign(direct), 0)
                for channel, gain in enumerate([1, 4, 16, 64], 14):
                    x = raw + gain * direct[-1]
                    expected[:, channel] = np.where(abs(x) > 1e-12, np.sign(x), 0)
            rows = np.nonzero((state[..., np.arange(128) % 16] == s) & ~live)
            self.assertGreater(len(rows[-1]), 0)
            got = decision.transpose(1, 2, 3, 4, 6, 0, 5)[rows]
            np.testing.assert_array_equal(got, expected.transpose(2, 0, 1)[rows[-1]])

    def test_reply_controls_decision_without_target(self):
        baseline = _run(self.data, self.fixed)
        self.data["index"][:, 2] = 9
        self.data["historyIndex"][:, 2] = 9
        swapped = _run(self.data, self.fixed, lambda g, s, x: _execute(g, 1 - s, x))
        for left, right, axis in zip(baseline[1:], swapped[1:], (2, 2, 3), strict=True):
            np.testing.assert_array_equal(left, np.flip(right, axis))

    def test_bad_blank_capture(self):
        self.fixed["choice"][0, 0, 0] = 1
        with self.assertRaises(ValueError):
            _run(self.data, self.fixed)
