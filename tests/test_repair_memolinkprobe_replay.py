"""Synthetic checks of two-stage link probing without hidden inputs to replay."""

import unittest

import numpy as np
from rtm_repair_memolinkprobe_filter import infer
from rtm_repair_memolinkprobe_replay import _best, replay


def fixture():
    prob = np.random.default_rng(82).dirichlet(np.ones(4), size=8192)
    prob[:12] = 0.25
    prob[12:24] = [0.1, 0.1, 0.1, 0.7]
    source, relation = np.arange(8192) % 4, np.arange(8192) % 3
    bits = np.column_stack((source // 2, source % 2, relation == 0, relation == 1))

    def reveal(step, probe):
        return np.take_along_axis(bits, probe, axis=1)

    return prob, infer(prob, reveal)


class LinkProbeReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob, cls.h = fixture()

    def test_posterior_and_lexicographic_fixed_probes(self):
        h = self.h
        paths = replay(self.prob, h)
        self.assertFalse(np.shares_memory(paths, h["paths"]))
        np.testing.assert_array_equal(
            h["probe"][0, 2:], [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
        )
        np.testing.assert_array_equal(h["post"][0, 0, 0], np.array([7, 3, 3, 3]) / 16)
        # Observing source 01 leaves every relation possible.
        np.testing.assert_array_equal(h["post"][1, 2, 2], [0.25, 0.5, 0.25, 0])
        np.testing.assert_array_equal(h["belief"][1, 2, 2], [0.5, 0.25, 0.25])
        # The two link probes alone identify the relation, and no link
        # fixes the target to 00 regardless of the source.
        np.testing.assert_array_equal(h["belief"][:3, 7, 2], np.eye(3))
        np.testing.assert_array_equal(h["post"][2, 7, 2], [1, 0, 0, 0])
        np.testing.assert_array_equal(h["post"][0, 7, 2], self.prob[0])
        np.testing.assert_array_equal(paths[0, 7], [0, 0, 0])

    def test_two_step_choice_depends_on_the_revealed_branch(self):
        replay(self.prob, self.h)
        # For source prior (.1, .1, .1, .7) the two-step plan asks about
        # the normal link first, whereas myopic selection asks source bit 0.
        plans = self.h["probe"][12:15]
        np.testing.assert_array_equal(plans[:, 0], [[2, 0], [2, 3], [2, 3]])
        np.testing.assert_array_equal(plans[:, 1, 0], 0)
        np.testing.assert_array_equal(
            _best(np.array([[0.5, 0.5 + 5e-13], [0.5, 0.5 + 2e-12]])), [0, 1]
        )

    def test_reject_changed_probes_answers_and_paths(self):
        h = self.h
        for key, index, message in (
            ("probe", (0, 2, 0), "probe at 0"),
            ("probe", (14, 0, 1), "probe at 1"),
            ("paths", (12, 1, 2), "paths"),
        ):
            bad = h[key].copy()
            bad[index] ^= 1
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, message):
                replay(self.prob, {**h, key: bad})
        bad = h["answer"].copy()
        bad[0, 2, 0] ^= 1
        with self.assertRaisesRegex(ValueError, "answers"):
            replay(self.prob, {**h, "answer": bad})

    def test_reject_malformed_and_mismatched_probabilities(self):
        h = self.h
        for key in ("post", "belief"):
            bad = h[key].copy()
            bad[0, 0, 0] = bad[0, 0, 0, ::-1]
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                replay(self.prob, {**h, key: bad})
        with self.assertRaisesRegex(ValueError, "prob"):
            replay(self.prob * 0.9, h)
        with self.assertRaisesRegex(ValueError, "answer"):
            replay(self.prob, {**h, "answer": h["answer"].astype(float)})
