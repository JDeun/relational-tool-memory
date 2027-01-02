"""Compare sparse CPU execution with the original paired dual ridge on toy text."""

import unittest

import numpy as np
import rtm_repair_memodayfresh_text as sparse
import rtm_repair_memodaysubject_reference as dense


def pairs(n, seed, suffix):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n // 2):
        if i % 2:
            a, b = "강", "언덕"
        else:
            a, b = "Tree", "ßky"
        left, right = rng.choice(["go", "stay", "밤", "a", "ä", "x"], size=2)
        for x, z in ((a, b), (b, a)):
            rows.append(f" {left}   {x}!\n{right} {z}. {suffix}{i} ")
    ids = rng.permutation(n)
    return np.asarray(rows)[ids], ids.argsort()[ids ^ 1], 1 - 2 * (ids % 2)


class SparseTextTest(unittest.TestCase):
    def setUp(self):
        self.train, self.left, self.y = pairs(128, 83, "seen")
        self.test, self.right, _ = pairs(256, 104, "unseen§")
        self.head = sparse.fit(self.train, self.left, self.y)

    def test_dual_agreement_and_batches(self):
        x = dense._text(self.train, self.test, np.r_[self.left, 128 + self.right])
        expected = dense._predict(x, self.y)[0]
        twin = self.test[self.right]
        actual = sparse.predict(self.head, self.test, twin)
        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, (256,))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(actual, -actual[self.right])
        self.assertGreater(np.max(np.abs(actual)), 0.01)
        parts = [
            sparse.predict(
                self.head, self.test[i : i + 7].tolist(), twin[i : i + 7].tolist()
            )
            for i in range(0, 256, 7)
        ]
        np.testing.assert_array_equal(np.concatenate(parts), actual)
        self.assertEqual(sparse.predict(self.head, [], []).shape, (0,))

    def test_head_uses_only_training_vocabulary(self):
        known = {g for row in dense.ridge._counts(self.train, 128) for g in row}
        self.assertEqual(set(self.head), known)
        self.assertTrue(
            all(type(v) is float and np.isfinite(v) for v in self.head.values())
        )
        self.assertFalse(any("§" in gram for gram in self.head))

    def test_zero_contrasts_unknown_terms_and_repeated_context(self):
        # Reversing the two words in identical local contexts leaves every
        # 2–4-gram count unchanged. A second pair has only unseen features.
        left = ["abc tree xyz / abc sky xyz", "αβγδ", "  ß   x\n"]
        right = ["abc sky xyz / abc tree xyz", "δεζη", "ss x"]
        np.testing.assert_array_equal(
            sparse.predict(self.head, left, right), np.zeros(3)
        )
        zero = sparse.fit(["same"] * 128, self.left, self.y)
        np.testing.assert_array_equal(sparse.predict(zero, ["same"], ["other"]), [0.0])

    def test_invalid_inputs(self):
        for bad in (
            self.left[:-1],
            self.left.astype(float),
            np.arange(128),
            self.left + 1,
        ):
            with self.assertRaises(ValueError):
                sparse.fit(self.train, bad, self.y)
        for bad in (self.y[:, None], self.y * 2, self.y.astype(bool), np.ones(128)):
            with self.assertRaises(ValueError):
                sparse.fit(self.train, self.left, bad)
        for bad in ([""] * 128, self.train[1:], self.train[:, None]):
            with self.assertRaises(ValueError):
                sparse.fit(bad, self.left, self.y)
        with self.assertRaises(TypeError):
            sparse.predict(self.head, "aa", "bb")
        for a, b in ((["ok"], []), ([" "], ["ok"]), ([1], ["x"])):
            with self.assertRaises(ValueError):
                sparse.predict(self.head, a, b)
