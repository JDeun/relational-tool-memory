import unittest

import numpy as np
from rtm_repair_tagbank_check import physical


def _toy():
    rng = np.random.default_rng(710113)
    past = np.array(list(np.ndindex(8, 2, 2, 2)))
    index = rng.permutation(np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0))
    order = np.stack(
        [
            rng.permutation(np.flatnonzero((past[:, :2] == row[:2]).all(1)))
            for row in index
        ]
    )
    data = {
        "historyIndex": past,
        "receipt": 1 - 2 * past[:, 2],
        "index": index,
        "order": order,
    }
    shape = (16, 128, 2, 4)
    ids = np.array([31, 290, 9])
    bank = rng.normal(size=(64, 3, 7)).astype("f")
    hidden = rng.normal(size=(128, 2, 5, 7)).astype("f")
    # A large displacement makes rounding after the write measurable.
    bank[0, 1, 0] = 2**24
    raw = {
        "tokens": np.repeat(rng.integers(40, 70, (128, 1)), 2, axis=1),
        "historyTokens": np.repeat(rng.integers(9, 22, (64, 1)), 3, axis=1),
        "tagIds": ids,
        "bank": bank,
        "hidden": hidden,
        "labels": np.zeros(shape, dtype=np.int8),
        "marker": np.full(shape, ids[0]),
        "delta": np.zeros(shape),
        "dot": np.zeros(shape),
    }
    for k, row, swap, slot in np.ndindex(shape):
        if k == 0:
            continue
        r = order[row, slot]
        g, lang, side, v = past[r]
        if (not v and k in (5, 12)) or (v and k in (6, 13)):
            continue
        flip = k in (2, 9, 3 + v, 10 + v) or (k == 14 and g == 2)
        b = side ^ swap ^ int(flip)
        raw["labels"][k, row, swap, slot] = 1 - 2 * b
        if k <= 6:
            raw["marker"][k, row, swap, slot] = ids[1 + b]
            continue
        src = [r] if k != 7 else np.where((past[:, 0] == g) & (past[:, 1] == lang))[0]
        target = bank[src, 1 + b].astype(float).mean(0)
        neutral = bank[src, 0].astype(float).mean(0)
        old = hidden[row, swap, slot].astype(float)
        change = (old + (target - neutral)).astype("f") - old
        contrast = bank[r, 1].astype(float) - bank[r, 2]
        # Use the same elementwise reduction even for very large projections.
        power = np.sum(np.square(old))
        raw["delta"][k, row, swap, slot] = np.sqrt(np.sum(change**2)) / np.sqrt(power)
        raw["dot"][k, row, swap, slot] = np.sum(change * contrast) / power
    return data, raw


class TagBankVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw = _toy()

    def test_replay_and_absolute_tolerance(self):
        err = physical(self.data, self.raw)
        self.assertEqual(err.shape, (2,))
        self.assertEqual(err.dtype, np.float64)
        np.testing.assert_allclose(err, 0, atol=1e-10)
        delta, dot = self.raw["delta"].copy(), self.raw["dot"].copy()
        row = np.flatnonzero(self.data["index"][:, 0] == 3)[0]
        delta[8, row, 1, 0] += 1e-6
        dot[8, row, 1, 0] -= 1.5e-6
        err = physical(self.data, dict(self.raw, delta=delta, dot=dot))
        np.testing.assert_allclose(err, [1e-6, 1.5e-6], atol=1e-12, rtol=0)

    def test_incorrect_assignments(self):
        for key, pos in (
            ("historyIndex", (0, 2)),
            ("index", (2, 2)),
            ("receipt", 3),
            ("order", (0, 1)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                wrong = self.data[key].copy()
                wrong[pos] += 1
                physical({**self.data, key: wrong}, self.raw)

    def test_invalid_shapes_and_states(self):
        for key, value in (
            ("bank", self.raw["bank"].astype(float)),
            ("bank", np.zeros_like(self.raw["bank"])),
            ("hidden", self.raw["hidden"][:, :, :4]),
            ("hidden", np.full_like(self.raw["hidden"], np.nan)),
            ("tagIds", np.array([2, 0, 2])),
            ("historyTokens", np.zeros((64, 3), int)),
            ("tokens", self.raw["tokens"].astype(float)),
            ("delta", None),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                physical(self.data, {**self.raw, key: value})
        hidden = self.raw["hidden"].copy()
        hidden[21, 1, 4] = 0
        with self.assertRaises(ValueError):
            physical(self.data, dict(self.raw, hidden=hidden))

    def test_corrupt_labels_tokens_and_measures(self):
        row = np.flatnonzero(self.data["index"][:, 0] == 2)[0]
        omitted = np.argwhere(self.raw["labels"][12] == 0)[0]
        for key, pos, amount in (
            ("tokens", (7, 1), 1),
            ("historyTokens", (4, 0), 1),
            ("labels", (0, row, 0, 1), 1),
            ("labels", (3, row, 1, 2), 1),
            ("labels", (14, row, 0, 3), -1),
            ("marker", (1, row, 1, 2), 1),
            ("marker", (8, row, 1, 1), 1),
            ("dot", (0, row, 0, 1), 1e-9),
            ("delta", (6, row, 0, 1), 1e-9),
            ("delta", (12, *omitted), 1e-9),
            ("dot", (7, row, 0, 1), 2.1e-6),
            ("delta", (10, row, 0, 0), 2.1e-6),
            ("dot", (14, row, 1, 2), 0.01),
            ("delta", (15, row, 1, 2), np.nan),
        ):
            with self.subTest(key=key, pos=pos), self.assertRaises(ValueError):
                wrong = self.raw[key].copy()
                wrong[pos] += amount
                physical(self.data, {**self.raw, key: wrong})

    def test_reject_unsigned_or_shared_write_in_place_of_episode(self):
        for key in ("dot", "delta"):
            wrong = self.raw[key].copy()
            if key == "dot":
                wrong = np.abs(wrong)
            else:
                wrong[8] = wrong[7]
            with self.subTest(key=key), self.assertRaises(ValueError):
                physical(self.data, {**self.raw, key: wrong})
