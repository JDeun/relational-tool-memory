"""Artificial notices for role and paired-outcome replay."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayanchor_recount as audit
from rtm_repair_memodayanchor_names import normalize
from test_repair_memodaycontext_recount import _fixture


def _notices(split):
    rows = []
    for i in range(16 if split == "train" else 32):
        code = i + (0 if split == "train" else 16)
        for names, patterns in (
            (
                ("Lake", "Crest"),
                (
                    "{0} honors, {1} resets. For {2}?",
                    "{1} resets, {0} honors. For {2}?",
                ),
            ),
            (
                ("해솔", "초원"),
                (
                    "{0}은 보존, {1}은 초기화. {2}에서는?",
                    "{1}은 초기화, {0}은 보존. {2}에서는?",
                ),
            ),
        ):
            for flip in range(2):
                for target in names:
                    text = f"{code}. " + patterns[i % 2].format(
                        names[flip], names[1 - flip], target
                    )
                    rows.append((text, tuple(sorted(names)), *normalize(text, names)))
    return rows


class AnchorRecountTest(unittest.TestCase):
    def setUp(self):
        _, self.episodes, base, self.shuffle = _fixture()
        self.pred = np.stack([base, base, base])
        self.public = {}
        strings, cities = {}, {}
        for split, keys in (
            ("train", ("trainPrompts", "trainMarked", "trainOpposite")),
            ("test", ("prompts", "marked", "opposite")),
        ):
            texts, pairs, marked, reversed_texts = zip(*_notices(split), strict=True)
            strings[split] = list(texts)
            cities[split] = list(pairs)
            rows = np.arange(128) if split == "train" else self.shuffle
            for key, data in zip(keys, (texts, marked, reversed_texts), strict=True):
                self.public[key] = np.array(data)[rows]
        self.enterContext(patch.object(audit, "bank", strings.__getitem__))
        self.enterContext(patch.object(audit, "places", cities.__getitem__))

    def test_disjoint_metrics_paths_and_seeds(self):
        self.pred[0, :, :, 2] = self.episodes["test"][:, 0]
        index = self.shuffle % 2 == 0
        self.pred[1, 1, :, 1, index] = (self.pred[1, 1, :, 1, index] + 1) % 8
        self.pred[2, 0, 2, -1, 0, 0] ^= 1
        scores = audit.check(self.public, self.episodes, self.pred)
        expected = np.ones((3, 2, 2, 13))
        expected[0, 0, :, 2] = 0.5
        expected[0, 1, :, 2] = 0
        expected[1, :, 1, 1] = 0.5
        expected[2, :, 0, -1] -= 1 / np.array([3 * 8192, 3 * 4096])
        np.testing.assert_allclose(scores, expected, atol=1e-15, rtol=0)
        reverse = self.public.copy()
        for key in ("prompts", "marked", "opposite"):
            reverse[key] = reverse[key][::-1]
        np.testing.assert_array_equal(
            audit.check(reverse, self.episodes, self.pred[..., ::-1, :]), scores
        )

    def test_incorrect_role_and_order(self):
        for key in self.public:
            bad = self.public.copy()
            bad[key] = bad[key].copy()
            bad[key][0] = ""
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit.check(bad, self.episodes, self.pred)
        switched = {
            **self.public,
            "opposite": self.public["marked"],
            "marked": self.public["opposite"],
        }
        with self.assertRaises(AssertionError):
            audit.check(switched, self.episodes, self.pred)
        reordered = {
            k: v[::-1] if k.startswith("train") else v for k, v in self.public.items()
        }
        with self.assertRaises(AssertionError):
            audit.check(reordered, self.episodes, self.pred)

    def test_bad_recovery_and_outputs(self):
        for key in ("trainY", "wrong", "test", "restored"):
            changed = self.episodes[key].copy()
            changed[0, 1] ^= 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit.check(self.public, {**self.episodes, key: changed}, self.pred)
        with self.assertRaises(ValueError):
            audit.check(self.public, self.episodes, self.pred[:2])
        self.pred[0, 1, 2, 3, 4, 5] = -1
        with self.assertRaises(ValueError):
            audit.check(self.public, self.episodes, self.pred)
