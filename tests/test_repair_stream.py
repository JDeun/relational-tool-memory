"""Regression checks for causal audit records, drift and trust controls."""

import unittest

import numpy as np
import rtm_repair_stream_verify as verify


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.a = verify.data.report()

    def test_family_and_label_split(self):
        a = self.a
        self.assertEqual(len(a["train"]), 24)
        self.assertEqual(a["learn_observed"].shape, (4096, 7))
        self.assertEqual(a["test_observed"].shape, (192, 6))
        self.assertTrue((a["learn_family"] < 3).all())
        self.assertTrue((a["test_family"] >= 3).all())
        self.assertNotIn("topic", a)
        self.assertNotIn("hazard", a)
        self.assertNotIn("target", a)

    def test_one_damaged_forecast(self):
        a = self.a
        x = a["test_forecasts"].copy()
        x[3, -1] ^= 1
        actual = verify.data.recover({**a, "test_forecasts": x}, "test_")
        np.testing.assert_array_equal(
            np.argwhere(actual != a["test_observed"]), [[3, 5]]
        )
        x[3, -1] ^= 1
        np.testing.assert_array_equal(
            verify.data.recover({**a, "test_forecasts": x}, "test_"), a["test_observed"]
        )

    def test_refuse_unidentified_change(self):
        a = self.a
        after = a["test_after"].copy()
        after[0, 1] = a["test_before"][0, 1]
        with self.assertRaises(ValueError):
            verify.data.recover({**a, "test_after": after}, "test_")

    def test_permutation_is_not_count(self):
        test = self.a["test_observed"][:64]
        law = verify.score.likelihood(test)
        verify.close(law, verify.damage.check.mass(test))
        p = law[:, :, 1] / law.sum(-1)
        self.assertAlmostEqual(p[0, 3], p[0, 48])
        self.assertGreater(p[1, 3], p[1, 48])
        self.assertGreater(p[2, 3], p[2, 48])

    def test_known_topic_ceilings(self):
        law = verify.score.likelihood(self.a["test_observed"][:64])
        links = self.a["cases"]
        topics = np.arange(2)
        best = verify.damage.choices(topics, links, law[:, :, 1] >= law[:, :, 0])
        success = verify.damage.check.expected(topics, links, best, law).mean((1, 2))
        verify.close(success.diagonal(), 0.5 + 0.375 * (1 + law.max(-1).sum(-1)) / 2)
        self.assertTrue((success <= success.diagonal() + 1e-12).all())

    def test_earlier_scores_unchanged(self):
        b = verify.io.load(verify.train.DEST, verify.PINS[6274])
        for s in (0, 1):
            prob = verify.recurrent(b, s, b["test"])
            other = verify.recurrent(b, s, b["test"][np.arange(64) ^ 1])
            verify.close(prob[:, :5], other[:, :5])
            self.assertGreater(np.max(abs(prob[:, 5] - other[:, 5])), 0.05)
