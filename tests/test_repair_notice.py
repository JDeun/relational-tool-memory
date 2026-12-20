"""Selective-verification checks independent of held model outputs."""

import unittest

import numpy as np
import rtm_repair_notice_detail as detail

target = detail.target
probe = target.probe
data = target.data


class NoticeTests(unittest.TestCase):
    def test_blinding(self):
        _, a = data.report()
        self.assertEqual(a["train"].shape, (24,))
        self.assertNotIn("topic", a)
        self.assertNotIn("target", a)
        self.assertEqual(a["current"].shape, (48, 2))
        self.assertTrue((np.bincount(a["family"]) == 8).all())
        np.testing.assert_array_equal(a["current"][:, 0] != a["current"][:, 1], True)

    def test_unknown_receipt_is_rejected(self):
        book = np.array([["input", "ok"], ["input", "wrong"]])
        with self.assertRaises(ValueError):
            probe.decode(np.array([0, 0]), 1, ("input", "?"), book)
        with self.assertRaises(ValueError):
            probe.decode(np.array([0, 0]), 1, ("input", "ok"), book[[0, 0]])

    def test_selected_axis_only(self):
        book = probe.codebook()
        for f, j in np.ndindex(6, 2):
            old = np.array([0, 1])
            decoded = probe.decode(old, j, book[f, j, 1 - old[j]], book[f, j])
            self.assertNotEqual(decoded[j], old[j])
            self.assertEqual(decoded[1 - j], old[1 - j])
            np.testing.assert_array_equal(old, [0, 1])

    def test_all_worlds_possible(self):
        cases = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        x = target.weights(np.array([0, 1]), cases)
        self.assertTrue((x > 0).all())
        np.testing.assert_allclose(x.sum(-1), 0.25)
        np.testing.assert_allclose(x[0], x[1, ::-1])
        np.testing.assert_allclose(x[0, 1], 0.65 * x[0, 0] + 0.35 * x[0, 3])

    def test_worst_tool_cannot_be_hidden(self):
        family = np.repeat([3, 4, 5], 8)
        phrases = np.tile([2, 3, 4, 5], 6)
        success = np.full((2, 2, 9, 24, 4), 0.5)
        success[:, :, 0] = 0.65
        success[:, :, 6, :8] = 0.68
        result = detail.summarize(family, phrases, success)
        self.assertTrue(result["checks"][..., :2].all())
        self.assertFalse(result["passes"].any())
        success[:, :, 6, :8] = 0.67
        self.assertTrue(detail.summarize(family, phrases, success)["passes"].all())
