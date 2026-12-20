"""Synthetic checks of the independent historical-notice features."""

import unittest

import numpy as np
from rtm_repair_notice_reference import features


def _prompt(note):
    line = f"Sample family update. {note}\n"
    return [line + "A. oak\nB. fir", line + "A. fir\nB. oak"]


class TestRepairNoticeReference(unittest.TestCase):
    def setUp(self):
        family = np.tile([2, 5, 4, 0, 3, 1], 8)
        cases = np.array([[1, 1], [0, 0], [1, 0], [0, 1]])
        history = np.full((6, 2, 2, 9, 2, 3), "same", dtype="<U8")
        history[..., 0] = "input"
        for f, link, topic in np.ndindex(6, 2, 2):
            recent = (f + link + topic) % 2
            h = history[f, link, topic]
            h[0, recent, 2] = "changed"
            h[1:3, 1 - recent, 2] = "changed"
            h[8, recent, 2] = "changed"
        self.a = {
            "family": family,
            "cases": cases,
            "history": history,
            "past": np.array(
                [
                    [
                        [_prompt("oak oak ash"), _prompt("fir")],
                        [_prompt("Elm"), _prompt("Oak")],
                    ]
                ]
                * 6
            ),
            "current": np.array([_prompt("Oak oak, FIR! 123")] * 48),
        }
        self.x = np.zeros((72, 2, 3), dtype=np.float32)
        old = self.x[48:].reshape(6, 2, 2, 2, 3)
        for f, channel in np.ndindex(6, 2):
            old[f, channel, 0, :, channel] = f + 1
            old[f, channel, 1, :, channel] = -(f + 1)
        self.x[:48, :, 0] = 2
        self.x[:48, :, 1] = -1
        self.x[:48, :, 2] = 100

    def test_shuffled_families_and_independent_link_columns(self):
        sim, sign, words = features(self.a, self.x)
        self.assertEqual(sim.shape, (48, 2))
        self.assertEqual(sign.shape, (48, 4, 2))
        self.assertEqual(words.shape, (48, 2))
        for i, family in enumerate(self.a["family"]):
            np.testing.assert_allclose(
                sim[i], np.tanh(np.array([2, -1]) / (family + 1))
            )
            for j, (episode, aggregate) in enumerate(self.a["cases"]):
                self.assertEqual(sign[i, j, 0], (-1) ** (family + episode))
                self.assertEqual(sign[i, j, 1], (-1) ** (family + aggregate + 1))

    def test_average_in_double_precision_and_coincident_endpoints(self):
        base = 2**24
        self.x[:] = 0
        self.x[:48, :, 0] = [base + 2, base + 4]
        old = self.x[48:].reshape(6, 2, 2, 2, 3)
        old[:, 0, 0, :, 0] = base + 4
        old[:, 0, 1, :, 0] = base
        sim = features(self.a, self.x)[0]
        self.assertEqual(sim.dtype, np.float64)
        np.testing.assert_allclose(sim[:, 0], np.tanh(0.5))
        np.testing.assert_array_equal(sim[:, 1], 0)
        np.testing.assert_array_equal(features(self.a, self.x[:, ::-1])[0], sim)

    def test_word_sets_ignore_prefix_options_punctuation_and_repetition(self):
        words = features(self.a, self.x)[2]
        np.testing.assert_allclose(words[:, 0], 0.5 - 1 / np.sqrt(2))
        np.testing.assert_allclose(words[:, 1], -1 / np.sqrt(2))
        self.a["current"] = np.array([_prompt("fIR-OAK")] * 48)
        np.testing.assert_array_equal(features(self.a, self.x)[2], words)

    def test_receipts_drive_sign_and_must_distinguish_topics(self):
        before = features(self.a, self.x)[1]
        history = self.a["history"]
        history[..., 0, :, :] = history[..., 0, ::-1, :].copy()
        after = features(self.a, self.x)[1]
        np.testing.assert_array_equal(after[..., 0], -before[..., 0])
        np.testing.assert_array_equal(after[..., 1], before[..., 1])
        history[3, 1, 0] = history[3, 1, 1]
        with self.assertRaisesRegex(ValueError, "opposite"):
            features(self.a, self.x)

    def test_bad_indices_and_nonfinite_embeddings(self):
        self.a["cases"][0] = self.a["cases"][1]
        with self.assertRaises(ValueError):
            features(self.a, self.x)
        self.a["cases"][0] = [1, 1]
        self.x[4, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            features(self.a, self.x)
