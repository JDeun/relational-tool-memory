"""Synthetic isolation and reference calculations for the R6735 intent split."""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_gatehold_data as data
import rtm_repair_gatehold_policy as policy

NAMES = ("ask_middle", "ask_residual", "ask_mlpInput")


def unit(row):
    return row / max(float(np.sqrt(row @ row)), 1e-15)


class GateholdTests(unittest.TestCase):
    def test_channel_layout_and_training_centers(self):
        rng = np.random.default_rng(3)
        ix = np.array([5, 2, 8, 0])
        packet = {name: rng.normal(size=(10, 2, 7)) for name in NAMES}
        packet["ask_residual"][:, 1] = packet["ask_residual"][:, 0]
        packet["ask_middle"][:, :, 0] = 8
        packet["ask_mlpInput"][:, :, 0] = 0
        want = []
        for i in range(10):
            pieces = []
            for name in NAMES:
                x = packet[name]
                for sign in (1, -1):
                    v = (x[:, 0] + sign * x[:, 1]) / 2
                    center = sum(v[j] for j in ix) / len(ix)
                    pieces.append(unit(v[i] - center))
            want.append(unit(np.concatenate(pieces)))
        actual = policy.features(packet, ix)
        self.assertEqual(actual.shape, (10, 42))
        np.testing.assert_allclose(actual, want, atol=1e-12, rtol=0)
        zero = policy.features({k: np.zeros_like(v) for k, v in packet.items()}, ix)
        np.testing.assert_array_equal(zero, np.zeros_like(actual))

    def test_small_vectors_and_swapped_displays(self):
        ix = np.array([0, 1])
        source = {name: np.zeros((3, 2, 2)) for name in NAMES}
        source["ask_middle"][2, :, 0] = [1e-15, 0]
        source["ask_mlpInput"][2, :, 1] = [1, 1]
        first = policy.features(source, ix)
        # Both middle-state blocks are half the normalization floor in norm.
        expected = np.zeros(12)
        expected[[0, 2, 9]] = [0.5, 0.5, 1.0]
        np.testing.assert_allclose(first[2], unit(expected), atol=1e-12, rtol=0)
        reversed_packet = {k: v[:, ::-1] for k, v in source.items()}
        swapped = policy.features(reversed_packet, ix)
        expected[2] *= -1
        np.testing.assert_allclose(swapped[2], unit(expected), atol=1e-12, rtol=0)

    def test_primal_ridge_and_unpenalized_bias(self):
        rng = np.random.default_rng(71)
        ix = np.array([3, 5, 1, 0, 9, 4])
        y = np.array([1, -1, 1, 1, 1, -1])
        x = rng.normal(size=(14, 11))
        x[:, -1] = x[:, 2]
        design = np.column_stack([np.ones(len(x)), x])
        train = design[ix]
        penalty = np.diag([0.0] + [0.1] * x.shape[1])
        coef = np.linalg.solve(train.T @ train + penalty, train.T @ y)
        result = policy.evaluate(x, ix, y)
        self.assertEqual(result.shape, (len(x),))
        np.testing.assert_allclose(result, design @ coef, atol=1e-11, rtol=0)
        flat = policy.evaluate(np.zeros_like(x), ix, y)
        np.testing.assert_allclose(flat, y.mean(), atol=1e-12, rtol=0)

    def test_independent_held_rows(self):
        rng = np.random.default_rng(45)
        ix = np.array([2, 5, 4, 8, 0, 9])
        y = np.array([1, -1, -1, 1, 1, -1])
        packet = {name: rng.normal(size=(12, 2, 4)) for name in NAMES}
        before = policy.features(packet, ix)
        for v in packet.values():
            v[1] *= -1000
        after = policy.features(packet, ix)
        keep = np.arange(12) != 1
        self.assertFalse(np.allclose(before[1], after[1]))
        np.testing.assert_allclose(before[keep], after[keep], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            policy.evaluate(before, ix, y)[keep],
            policy.evaluate(after, ix, y)[keep],
            atol=1e-11,
            rtol=0,
        )

    def test_lexical_train_only_and_casefold(self):
        text = np.array(
            ["Straße", "aAaAa", "새 문장", "STRASSE", "ZZZ", "aaZ", "새 문"]
        )
        ix = np.array([2, 0, 1])
        counts = []
        for sentence in text:
            s = sentence.casefold()
            counts.append(
                Counter(
                    s[i : i + n]
                    for i in range(len(s))
                    for n in (2, 3, 4)
                    if i + n <= len(s)
                )
            )
        vocab = sorted(set().union(*(counts[i] for i in ix)))
        reference = np.stack(
            [unit(np.array([row[k] for k in vocab], float)) for row in counts]
        )
        actual = policy.lexical(text, ix)
        self.assertEqual(actual.shape, reference.shape)
        # Vocabulary order is immaterial, including when some grams never recur.
        np.testing.assert_allclose(
            actual @ actual.T, reference @ reference.T, atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(actual[0], actual[3])
        np.testing.assert_array_equal(actual[4], 0)
        np.testing.assert_allclose(np.linalg.norm(actual[5]), 1, atol=1e-12)

    def test_synthetic_rendered_split_and_both_orders(self):
        def questions(prefix):
            return np.array(
                [[f"{prefix} {i} use", f"{prefix} {i} omit"] for i in range(8)]
            )

        dev = SimpleNamespace(EN=questions("train en"), KO=questions("train ko"))
        held = np.stack([questions("held en"), questions("held ko")])
        old = np.array([f"prior question {i}." for i in range(96)])
        language = np.arange(48) % 2
        full = np.full((1752, 2), "", dtype="<U150")
        for i, lang in enumerate(language):
            stem = f"body {i}\n{old[36 * lang + 28]}\n"
            full[14 * 96 + i] = [stem + "A. yes\nB. no", stem + "A. no\nB. yes"]
        z = {
            "question": old,
            "locale": np.repeat([0, 1, 0, 1], [36, 36, 12, 12]),
            "language": language,
            "family": np.arange(48) // 8,
            "full": full,
        }
        with patch.multiple(data, dev=dev, EN=held[0], KO=held[1]):
            a = data.prepare(z)
            with self.assertRaises(ValueError):
                data.prepare({**z, "question": np.r_[old[:-1], held[0, 3, :1]]})
        train, test, ordinary = a["trainIndex"], a["heldIndex"], a["ordinaryIndex"]
        all_rows = np.concatenate([train, test.ravel(), ordinary])
        np.testing.assert_array_equal(np.sort(all_rows), np.arange(104))
        np.testing.assert_array_equal(a["question"][test], held)
        np.testing.assert_array_equal(a["question"][ordinary], old[72:])
        expected_train = np.concatenate(
            [old[28:36], dev.EN.ravel(), old[64:72], dev.KO.ravel()]
        )
        np.testing.assert_array_equal(a["question"][train], expected_train)
        np.testing.assert_array_equal(a["trainY"], np.tile([1, -1], 24))
        np.testing.assert_array_equal(
            np.sort(a["row"]), np.repeat(np.sort(test.ravel()), 24)
        )
        for i, (j, role, body) in enumerate(np.ndindex(8, 2, 48)):
            lang = language[body]
            row = a["row"][i]
            self.assertEqual(a["locale"][row], lang)
            self.assertEqual(row, test[lang, j, role])
            stem = f"body {body}\n{held[lang, j, role]}\n"
            self.assertEqual(a["prefix"][i], stem)
            self.assertEqual(a["full"][i, 0], stem + "A. yes\nB. no")
            self.assertEqual(a["full"][i, 1], stem + "A. no\nB. yes")
        for i, (first, second) in enumerate(a["ask"]):
            ask, yes, no = data.HISTORY[a["locale"][i]]
            stem = f"{ask}\n{a['question'][i]}\n"
            self.assertEqual(first, stem + f"A. {yes}\nB. {no}\nAnswer:")
            self.assertEqual(second, stem + f"A. {no}\nB. {yes}\nAnswer:")


if __name__ == "__main__":
    unittest.main()
