"""Synthetic tests of prior inversion, counterexamples and conditional restart."""

import unittest

import numpy as np
from rtm_repair_memolinkchallenge_filter import infer
from rtm_repair_memolinkchallenge_replay import replay


def fixture():
    prob = np.random.default_rng(105).dirichlet(np.ones(4), size=8192)
    prob[:32] = 0.25
    prob[14] = [0.5, 0.5, 0, 0]
    count = np.arange(8192) % 9
    source, rule = np.arange(8192) // 8 % 4, np.arange(8192) % 8
    bits = np.column_stack(
        (source // 2, source % 2, rule // 4, rule // 2 % 2, rule % 2)
    )

    def reveal(step, choice):
        return np.take_along_axis(bits, choice, axis=1)

    return prob, count, infer(prob, count, reveal)


class ChallengeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob, cls.count, cls.h = fixture()

    def test_prior_shrinkage_and_symmetry(self):
        replay(self.prob, self.count, self.h)
        prior = self.h["prior"][:9]
        mass = prior[..., [1, 2, 4, 6, 7]].sum(axis=2)
        np.testing.assert_allclose(mass[4], [0.5, 0.5, 0.5, 0.25, 5 / 8, 0, 0.5])
        np.testing.assert_allclose(mass[:, 0] - 0.5, (mass[:, 1] - 0.5) / 2)
        np.testing.assert_allclose(mass[:, 0] + mass[::-1, 0], 1)
        self.assertAlmostEqual(mass[0, 1], (7**8 + 7) / (8 * (1 + 7**8)))
        np.testing.assert_array_equal(prior[:, 4], 1 / 8)

    def test_contradiction_and_source_or_rule_probe(self):
        current, future, novel = replay(self.prob, self.count, self.h)
        # With both singleton interventions positive, the original-only
        # method must recover rules 6 and 7 before choosing the final test.
        h = self.h
        np.testing.assert_array_equal(novel[[6, 7, 14]], True)
        np.testing.assert_array_equal(h["probe"][6:8, 5], [[2, 3, 4], [2, 3, 4]])
        np.testing.assert_array_equal(h["posterior"][6:8, 5], np.eye(8)[6:])
        np.testing.assert_array_equal(future[6:8, 5], [[3, 3, 0], [3, 3, 3]])
        # Here the source's low bit is more useful than intervention 4.
        np.testing.assert_array_equal(h["probe"][14, 5], [2, 3, 1])
        np.testing.assert_array_equal(
            h["posterior"][14, 5], [0, 0, 0, 0, 0, 0, 0.5, 0.5]
        )
        np.testing.assert_array_equal(future[14, 5], [3, 3, 0])
        self.assertEqual(current[14, 5], 3)
        # The fixed method always observes all three rule bits. Other
        # methods must not diagnose novelty by looking up an unseen bit.
        np.testing.assert_array_equal(novel[:8, 6], [0, 1, 1, 0, 1, 0, 1, 1])
        self.assertFalse(novel[1, 5])

    def test_reject_corrupted_records(self):
        h = self.h
        for name, index in (
            ("probe", (0, 0, 0)),
            ("probe", (14, 5, 2)),
            ("current", (6, 0)),
            ("future", (1, 2, 0)),
            ("novel", (6, 5)),
        ):
            bad = h[name].copy()
            bad[index] = 0 if bad[index] else 1
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(self.prob, self.count, {**h, name: bad})
        for name in ("prior", "posterior"):
            bad = h[name].copy()
            bad[6, 5] = np.full(8, 1 / 8)
            with self.subTest(name=name), self.assertRaisesRegex(AssertionError, name):
                replay(self.prob, self.count, {**h, name: bad})
        bad = h["answer"].copy()
        bad[6, 6, 2] ^= 1
        with self.assertRaisesRegex(ValueError, "answers"):
            replay(self.prob, self.count, {**h, "answer": bad})

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "count"):
            replay(self.prob, self.count + 1, self.h)
        with self.assertRaisesRegex(ValueError, "prob"):
            replay(self.prob[:, :2], self.count, self.h)
        with self.assertRaisesRegex(ValueError, "posterior"):
            replay(
                self.prob,
                self.count,
                {**self.h, "posterior": self.h["prior"].astype(float) * np.nan},
            )
