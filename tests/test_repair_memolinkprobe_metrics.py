"""Synthetic two-question tests without a model or stored panel."""

import unittest

import numpy as np
from rtm_repair_memolinkprobe_filter import infer
from rtm_repair_memolinkprobe_metrics import _comparison, metrics


class LinkProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        i = np.arange(8192)
        cls.state = i % 4
        cls.cause = (i // 4) % 3
        high, low = divmod(cls.state, 2)
        cls.truth = np.choose(cls.cause, (cls.state, 2 * low + high, 0))
        obs = np.column_stack((high, low, cls.cause == 0, cls.cause == 1))
        cls.prior = np.random.default_rng(42).dirichlet([3, 2, 2, 1], size=len(i))
        cls.h = infer(cls.prior, lambda _, q: np.take_along_axis(obs, q, axis=1))

    def test_true_state_and_joint_effects(self):
        z = metrics(self.truth, self.state, self.cause, self.h)
        correct = self.h["paths"] == self.truth[:, None, None]
        np.testing.assert_array_equal(z["counts"][:8], correct[:, :, 2].sum(0))
        self.assertEqual(z["counts"][8], np.sum(self.truth == self.state))
        self.assertEqual(z["counts"][9], correct[:, 0, 0].sum())
        np.testing.assert_array_equal(z["strataHits"].sum((0, 1)), z["counts"])
        np.testing.assert_array_equal(z["strataHits"][0, :, 8], z["strataN"][0])
        np.testing.assert_array_equal(z["strataHits"][2, 1:, 8], 0)
        np.testing.assert_array_equal(z["usage"].sum(-1), 8192)
        self.assertEqual(z["usage"][2, 0, 0], 8192)
        self.assertEqual(z["usage"][2, 1, 1], 8192)
        for row, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))):
            a, b = correct[:, 0, i], correct[:, 0, j]
            np.testing.assert_array_equal(
                z["effects"][row], [(b & ~a).sum(), (a & ~b).sum()]
            )

    def test_counterfactual_question_matches_alternate_reply(self):
        z = metrics(self.truth, self.state, self.cause, self.h)
        # Independent calls expose all-zero or all-one first replies. The
        # second reply cannot affect the second question already selected.
        counterfactual = []
        for bit in (0, 1):

            def reply(stage, q, bit=bit):
                return np.full_like(q, bit if stage == 0 else 0)

            counterfactual.append(infer(self.prior, reply)["probe"][:, :2, 1])
        a, b = counterfactual
        np.testing.assert_array_equal(z["adaptive"], (a != b).sum(0))
        for policy, left, right in np.ndindex(2, 4, 4):
            n = ((a[:, policy] == left) & (b[:, policy] == right)).sum()
            self.assertEqual(z["branches"][policy, left, right], n)

    def test_paired_reselection_and_thresholds(self):
        hits = np.zeros((8192, 10), bool)
        hits[:, [0, 8, 9]] = True
        hits[:4096, 2] = True
        hits[4096:, 7] = True
        hits[:, 1] = np.arange(8192) % 256 >= 2
        z = _comparison(hits)
        draws = np.random.default_rng(814903).integers(32, size=(4096, 32))
        left = (draws < 16).mean(1)
        expected = np.percentile(np.minimum(left, 1 - left), [2.5, 97.5])
        np.testing.assert_array_equal(z["interval"][0], expected)
        np.testing.assert_array_equal(z["delta"], [0.5, 2 / 256])
        self.assertTrue(z["improved"])
        hits[:, 1] = np.arange(8192) % 256 >= 1
        self.assertFalse(_comparison(hits)["improved"])
        hits[:, 1] = False
        hits[:, 4] = np.arange(8192) % 256 >= 5
        self.assertFalse(_comparison(hits)["improved"])
        hits[:, 4] = np.arange(8192) >= 256
        z = _comparison(hits)
        self.assertGreater(z["delta"][0], 0.02)
        self.assertEqual(z["interval"][0, 0], 0)
        self.assertFalse(z["improved"])

    def test_invalid_probe_or_state(self):
        probe = self.h["probe"].copy()
        probe[0, 0, 1] = probe[0, 0, 0]
        with self.assertRaisesRegex(ValueError, "repeated"):
            metrics(self.truth, self.state, self.cause, {**self.h, "probe": probe})
        with self.assertRaisesRegex(ValueError, "cause"):
            metrics(self.truth, self.state, self.cause + 1, self.h)
