"""Synthetic reversal pairs and exact-day disagreements for joint writes."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydual_recount as audit
from test_repair_memodayanchor_recount import _notices
from test_repair_memodaycontext_recount import _fixture


class DualRecountTest(unittest.TestCase):
    def setUp(self):
        _, self.d, base, self.shuffle = _fixture()
        self.pred = np.repeat(base[:, :, :1], 19, axis=2)
        self.target = base[0, 0, 0].copy()
        self.public = {}
        banks = {}
        for split, keys in (
            ("train", ("trainPrompts", "trainMarked", "trainOpposite")),
            ("test", ("prompts", "marked", "opposite")),
        ):
            text, names, left, right = zip(*_notices(split), strict=True)
            banks[split] = text, names
            rows = np.arange(128) if split == "train" else self.shuffle
            for key, v in zip(keys, (text, left, right), strict=True):
                self.public[key] = np.array(v)[rows]
        self.enterContext(patch.object(audit, "_notices", banks.__getitem__))

    def test_all_and_paired_accuracy(self):
        self.pred[:, :, 0] = self.d["test"][:, 0]
        city = self.shuffle % 2 == 1
        self.pred[1, :, 13, city] ^= 1
        self.pred[0, 1, 18, 0, 0] ^= 1
        expected = np.ones((2, 2, 19))
        expected[0, :, 0] = 0.5
        expected[1, :, 0] = 0
        expected[:, 1, 13] = 0.5
        expected[:, 0, 18] -= 1 / np.array([3 * 8192, 3 * 4096])
        actual = audit.check(self.public, self.d, self.pred)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
        reverse = self.public.copy()
        for key in ("prompts", "marked", "opposite"):
            reverse[key] = reverse[key][::-1]
        np.testing.assert_array_equal(
            audit.check(reverse, self.d, self.pred[..., ::-1, :]), actual
        )

    def test_both_wrong_can_still_disagree(self):
        pair = self.d["test"]
        other = np.where(self.target == pair[:, 0], pair[:, 1], pair[:, 0])
        outside = np.array(
            [
                next(day for day in range(8) if day not in candidates)
                for candidates in pair
            ]
        )
        # Scalar is wrong on rows 0 and 2, joint on rows 1 and 2, additive
        # on rows 0, 1 and 3. On row 2 the scalar and joint errors differ.
        branch = self.pred[1, 2]
        branch[0, [0, 2], 0] = other[[0, 2], 0]
        branch[13, 1, 0] = other[1, 0]
        branch[13, 2, 0] = outside[0]
        branch[18, [0, 1, 3], 0] = other[[0, 1, 3], 0]
        expected = {
            "outside": 1,
            "wrong": 2,
            "wrongCandidate": 1,
            "scalarDisagree": 3,
            "scalarFixed": 1,
            "scalarHarmed": 1,
            "scalarWrong": 2,
            "additiveDisagree": 3,
            "additiveFixed": 2,
            "additiveHarmed": 1,
            "additiveWrong": 3,
        }
        got = audit.effects(self.pred, self.target, pair)
        for key, n in expected.items():
            with self.subTest(key=key):
                want = np.zeros((2, 3), dtype=np.int64)
                want[1, 2] = n
                np.testing.assert_array_equal(got[key], want, strict=True)
        self.target[1, 1] = outside[1]
        with self.assertRaises(ValueError):
            audit.effects(self.pred, self.target, pair)

    def test_broken_bindings_or_correction(self):
        for key in self.public:
            bad = self.public[key].copy()
            bad[0] = ""
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit.check({**self.public, key: bad}, self.d, self.pred)
        with self.assertRaises(AssertionError):
            audit.check(self.public, {**self.d, "restored": self.d["wrong"]}, self.pred)
        with self.assertRaises(ValueError):
            audit.check(self.public, self.d, self.pred[:, :, :13])
        with self.assertRaises(ValueError):
            audit.effects(self.pred, self.target, self.d["test"][:, [0, 0]])
