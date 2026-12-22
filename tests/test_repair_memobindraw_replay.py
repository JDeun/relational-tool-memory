"""Synthetic comparisons of lexical feature ridge with the cosine-kernel replay."""

import unittest

import numpy as np
from rtm_repair_memobindraw_bag import direct
from rtm_repair_memobindraw_replay import replay


class RawReplayTest(unittest.TestCase):
    def test_bilingual_rank_deficient_and_swapped(self):
        train = (
            "Now read files. Before skip files.",
            "Now skip files. Before read files.",
            "직전에는 기록을 참조해요. 이번에는 기록을 치워요.",
            "직전에는 기록을 치워요. 이번에는 기록을 참조해요.",
        )
        labels = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        repeated = train * 8
        labels = np.tile(labels, (8, 1))
        test = (
            "NOW, read! files. Before skip files",
            "Before skip files. Now read files.",
            "이번에는 기록을 치워요. 직전에는 기록을 참조해요.",
            "unknown-symbol words. A different phrase.",
            "Now read files. Now READ files.",
        )
        result = replay(repeated, labels, test)
        want = direct(repeated, labels, test)
        self.assertEqual(result.shape, (len(test), 2, 2))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, want, atol=1e-9, rtol=0)
        np.testing.assert_allclose(result[0], -result[1], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(result[-1], 0)
        nonzero = np.abs(want) > 1e-9
        np.testing.assert_array_equal(result[nonzero] > 0, want[nonzero] > 0)

    def test_known_kernel_and_unknown_normalization(self):
        train = ["abc. XYZ."]
        labels = np.array([[1, -1]])
        text = ["abc, ABC. unknown.", "abc ghi. unknown.", "가나다. 라마바."]
        got = replay(train, labels, text)
        # abc abc has trigram abc twice, plus three distinct boundary triples.
        expected = (
            np.array([[1, 2 / np.sqrt(7)], [1 / np.sqrt(2), 1 / np.sqrt(5)], [0, 0]])
            / 2.01
        )
        np.testing.assert_allclose(got[..., 0], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(got[..., 1], -expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(got[0], replay(train, labels, text[:1])[0])

    def test_random_clauses_and_near_zero_signs(self):
        rng = np.random.default_rng(813)
        words = np.array(
            [
                "Straße",
                "STRASSE",
                "later",
                "apply",
                "read",
                "이제",
                "당시",
                "조사",
                "이력",
                "이번",
                "확인",
            ]
        )

        def clauses(size):
            return [
                f"{' '.join(left)}. {' '.join(right)}."
                for left, right in rng.choice(words, (size, 2, 6))
            ]

        train, test = clauses(80), clauses(40)
        labels = rng.choice([-1, 1], size=(80, 2))
        primary = direct(train, labels, test)
        audited = replay(train, labels, test)
        np.testing.assert_allclose(audited, primary, atol=1e-9, rtol=0)
        differing = (audited > 0) != (primary > 0)
        self.assertTrue((np.abs(primary[differing]) <= 1e-9).all())

    def test_opposite_labels_cancel_at_numerical_zero(self):
        train = ["Today use files. Yesterday skip logs."] * 2
        labels = np.array([[1, 1], [-1, -1]])
        # Both solves should give zero; last-bit noise can have either sign.
        for predict in (direct, replay):
            y = predict(train, labels, train[:1])
            np.testing.assert_allclose(y, 0.0, rtol=0, atol=1e-9)

    def test_malformed(self):
        train = ["Here. There."]
        label = np.array([[1, -1]])
        for test in (
            [],
            ["One."],
            ["One. Two. Three."],
            ["ok. missing."],
            ["!!!. Empty."],
            [3],
            train[0],
        ):
            with self.assertRaises((TypeError, ValueError)):
                replay(train, label, test)
        for y in (label[:0], label * 0, label.astype(float), label[:, 0]):
            with self.assertRaises(ValueError):
                replay(train, y, train)
