"""Synthetic policy pairs for attention-write decisions."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaykeys_recount as audit
from test_repair_memodayanchor_recount import _notices
from test_repair_memodaycontext_recount import _fixture


class KeysRecountTest(unittest.TestCase):
    def setUp(self):
        _, self.orders, original, shuffled = _fixture()
        self.days = np.repeat(original[:, :, :1], 23, axis=2)
        self.target = original[0, 0, 0].copy()
        self.pair = self.orders["test"]
        self.rows = (
            np.argsort(shuffled).reshape(-1, 4)[:, [0, 2, 3, 1]].reshape(32, 2, 2, 2)
        )
        self.public = {}
        banks = {}
        for split, keys in (
            ("train", ("trainPrompts", "trainMarked", "trainOpposite")),
            ("test", ("prompts", "marked", "opposite")),
        ):
            text, names, left, right = zip(*_notices(split), strict=True)
            banks[split] = text, names
            seq = np.arange(128) if split == "train" else shuffled
            for key, value in zip(keys, (text, left, right), strict=True):
                self.public[key] = np.array(value)[seq]
        self.enterContext(patch.object(audit, "_notices", banks.__getitem__))

    def test_scores_and_pair_partition(self):
        t, i = self.rows.reshape(-1, 2).T
        a, b = self.pair[0]
        outside = next(d for d in range(8) if d not in self.pair[0])
        branch = self.days[1, 2, 13]
        branch[[t[0], i[0]], 0] = b, a
        branch[i[1], 0] = a
        branch[t[2], 0] = b
        branch[t[3], 0] = outside
        self.days[:, :, 22] = self.pair[:, 0]
        stats = audit.effects(self.days, self.target, self.pair, self.rows)
        for key, value in (
            ("wrong", 5),
            ("wrongCandidate", 4),
            ("outside", 1),
            ("correctBoth", 4092),
            ("swappedBoth", 1),
            ("alwaysTrust", 1),
            ("alwaysIgnore", 1),
            ("outsidePair", 1),
        ):
            with self.subTest(key=key):
                want = np.full(
                    (2, 3), 4096 if key == "correctBoth" else 0, dtype=np.int64
                )
                want[1, 2] = value
                np.testing.assert_array_equal(stats[key], want, strict=True)
        expected = np.ones((2, 2, 23))
        expected[:, 1, 13] -= [5 / (3 * 8192), 4 / (3 * 4096)]
        expected[0, :, 22] = 0.5
        expected[1, :, 22] = 0
        np.testing.assert_allclose(
            audit.check(self.public, self.orders, self.days),
            expected,
            rtol=0,
            atol=1e-15,
        )

    def test_comparisons_including_distinct_errors(self):
        trust, ignore = self.rows.reshape(-1, 2).T
        a, b = self.pair[0]
        outside = next(d for d in range(8) if d not in self.pair[0])
        branch = self.days[0, 1]
        branch[13, trust[0], 0] = outside
        for n, method in enumerate((0, 19, 20, 21)):
            branch[method, ignore[:n], 0] = a
            if n % 2:
                branch[method, trust[0], 0] = b
        stats = audit.effects(self.days, self.target, self.pair, self.rows)
        for n, name in enumerate(("scalar", "swapValues", "equalKeys", "massChoice")):
            for suffix, value in (
                ("Wrong", n + n % 2),
                ("Fixed", n),
                ("Harmed", 1 - n % 2),
                ("Disagree", 1 + n),
            ):
                want = np.zeros((2, 3), dtype=np.int64)
                want[0, 1] = value
                np.testing.assert_array_equal(stats[name + suffix], want, strict=True)

    def test_bad_input(self):
        for key in self.public:
            bad = self.public[key].copy()
            bad[0] = ""
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit.check({**self.public, key: bad}, self.orders, self.days)
        with self.assertRaises(AssertionError):
            audit.check(
                self.public,
                {**self.orders, "restored": self.orders["wrong"]},
                self.days,
            )
        with self.assertRaises(ValueError):
            audit.check(self.public, self.orders, self.days[:, :, :22])
        duplicate = self.rows.copy()
        duplicate[1] = duplicate[0]
        for incorrect in (duplicate, self.rows[..., ::-1]):
            with self.assertRaises(ValueError):
                audit.effects(self.days, self.target, self.pair, incorrect)
