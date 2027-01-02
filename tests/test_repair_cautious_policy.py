"""Synthetic bilingual instruction folds and conservative activation rules."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_cautious_policy as policy


def unit(x):
    return x / np.maximum(np.sqrt((x * x).sum(1, keepdims=True)), 1e-15)


def reference(packet, text, index, y):
    """Explicit primal ridge with an intercept and an independent lexical design."""
    parts = []
    for key in ("ask_middle", "ask_residual", "ask_mlpInput"):
        left, right = packet[key].transpose(1, 0, 2)
        for value in (left + right, left - right):
            parts.append(unit(value - value[index].mean(0)))
    x = unit(np.column_stack(parts))
    words = []
    for s in text:
        s = s.casefold()
        words.append(
            [s[i : i + n] for i in range(len(s)) for n in (2, 3, 4) if i + n <= len(s)]
        )
    vocab = sorted({word for i in index for word in words[i]})
    lex = unit(np.array([[w.count(g) for g in vocab] for w in words], float))

    def solve(matrix):
        z = np.column_stack((matrix, np.ones(len(text))))
        penalty = np.diag([0.1] * matrix.shape[1] + [0.0])
        train = z[index]
        return z @ np.linalg.solve(train.T @ train + penalty, train.T @ y)

    return np.stack((solve(x), solve(lex)))


class CautiousPolicyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(84)
        index = rng.permutation(136)
        self.a = {
            "question": np.array(
                [f"{'Q' if i % 3 else 'q'}{i:03}" for i in range(136)]
            ),
            "row": np.tile(index[80:112], 24),
            "ordinaryIndex": index[112:],
            "trainIndex": index[:80],
            "trainY": np.tile([1, -1], 40),
        }
        self.packet = {
            name: rng.normal(size=(136, 2, 3))
            for name in ("ask_middle", "ask_residual", "ask_mlpInput")
        }
        self.packet["middle_mean"] = rng.normal(size=(768, 4))
        self.training = rng.normal(size=(120, 4))

    def test_oof_and_final_scores_match_separate_ridge(self):
        a = self.a
        v = policy.classify(a, self.packet)
        ix, y = a["trainIndex"], a["trainY"]
        ids = np.arange(80) // 2 % 20
        for pair in (0, 11, 12, 19):
            excluded = ids == pair
            ref = reference(self.packet, a["question"], ix[~excluded], y[~excluded])
            np.testing.assert_allclose(
                v["oof"][:, excluded], ref[:, ix[excluded]], atol=1e-12, rtol=0
            )
        threshold = np.maximum(v["oof"][:, 1::2].max(-1), 0)
        np.testing.assert_array_equal(threshold, v["threshold"])
        full = reference(self.packet, a["question"], ix, y)
        np.testing.assert_allclose(
            v["scores"][:2], full - threshold[:, None], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(v["scores"][2], full[0], atol=1e-12, rtol=0)
        old = ids < 12
        ref = reference(self.packet, a["question"], ix[old], y[old])
        np.testing.assert_allclose(v["prior48"], ref[0], atol=1e-12, rtol=0)

    def test_excluding_both_languages_and_both_roles(self):
        a = self.a
        before = policy.classify(a, self.packet)
        # Change only one role of the Korean member of pair 17.
        index = a["trainIndex"][75]
        a["question"][index] = "zzzz"
        self.packet["ask_middle"][index] *= -1000
        after = policy.classify(a, self.packet)
        for row in (34, 35, 74):
            np.testing.assert_array_equal(after["oof"][:, row], before["oof"][:, row])
        other = np.arange(136) != index
        np.testing.assert_array_equal(after["prior48"][other], before["prior48"][other])

    def test_held_row_cannot_move_threshold_or_other_predictions(self):
        a = self.a
        before = policy.classify(a, self.packet)
        index = a["row"][5]
        a["question"][index] = "yyyY"
        self.packet["ask_mlpInput"][index] = 1e6
        after = policy.classify(a, self.packet)
        other = np.arange(136) != index
        for k in ("threshold", "oof"):
            np.testing.assert_array_equal(before[k], after[k])
        np.testing.assert_array_equal(
            before["scores"][:, other], after["scores"][:, other]
        )
        self.assertFalse(
            np.array_equal(before["scores"][:, index], after["scores"][:, index])
        )

    def test_floor_tie_and_prefix_filter(self):
        # The first classifier has a positive false activation, the lexical
        # one has only negative scores on negative cases. Ties must stay off.
        def fitted(packet, text, index, y):
            if len(text) == 80:
                out = np.full((2, 80), 10.0)
                out[:, 1::2] = -0.3
                out[0, 17] = 0.4
                return out
            return np.full((2, 136), 0.4)

        with patch.object(policy, "_fit", side_effect=fitted):
            v = policy.decisions(self.a, self.packet, self.training, np.arange(24) - 3)
        np.testing.assert_array_equal(v["threshold"], [0.4, 0.0])
        self.assertEqual(v["active"].shape, (5, 8, 2, 48))
        self.assertFalse(v["active"][0].any())
        for gate in (1, 2):
            np.testing.assert_array_equal(v["active"][gate].ravel(), v["task"] > 0)
            np.testing.assert_array_equal(v["ordinary"][gate], np.arange(24) > 3)
        for key in ("active", "ordinary"):
            self.assertTrue(v[key][3].all())
            self.assertFalse(v[key][4].any())

    def test_reject_training_overlap_and_reversed_labels(self):
        self.a["ordinaryIndex"][0] = self.a["trainIndex"][0]
        with self.assertRaises(ValueError):
            policy.decisions(self.a, self.packet, self.training, np.ones(24))
        self.a["trainY"][1] = 1
        with self.assertRaises(ValueError):
            policy.classify(self.a, self.packet)


if __name__ == "__main__":
    unittest.main()
