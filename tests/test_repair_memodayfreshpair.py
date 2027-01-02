"""R9316 bilingual square construction and R9317 weighted ridge identities."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayfreshpair_data as d
from rtm_repair_memodayfreshpair_fit import fit, transform
from rtm_repair_memodayfreshpair_planetarium import ROWS as SKY
from rtm_repair_memodayfreshpair_workshop import ROWS as MAKERS

eq = np.testing.assert_array_equal
TEXT_KEYS = ("questions", "reports", "train_questions", "train_reports")


def panel(**overrides):
    previous = {key: np.array(["placeholder"]) for key in TEXT_KEYS}
    with patch.object(d.focus, "read", return_value=previous | overrides) as read:
        result = d.report()
        read.assert_called_once_with(9267)
    return result


class FreshPanel(unittest.TestCase):
    def test_independent_clauses_in_alternating_order(self):
        self.assertEqual((len(SKY), len(MAKERS)), (8, 8))
        rows = np.asarray(SKY + MAKERS)
        self.assertEqual(rows.shape, (16, 2, 6))
        self.assertEqual(len(set(rows.flat)), 192)
        _, data = panel()
        for context, pair in enumerate(rows):
            for lang, (q1, q2, *reports) in enumerate(pair):
                with self.subTest(context=context, language=lang):
                    slot = context * 4 + lang
                    eq(data["questions"][[slot, slot + 2]], [q1, q2])
                    eq(data["reports"][[slot, slot + 2]], [reports, reports])
                    clauses = [text.split(". ") for text in reports]
                    if context % 2:
                        clauses = [parts[::-1] for parts in clauses]
                    (yes1, yes2), yn, ny, (no1, no2) = clauses
                    self.assertNotEqual(yes1, no1)
                    self.assertNotEqual(yes2, no2)
                    self.assertEqual(yn, [yes1, no2])
                    self.assertEqual(ny, [no1, yes2])

    def test_all_previous_text_keys_reject_overlap(self):
        for key in TEXT_KEYS:
            for text in (SKY[0][0][0], MAKERS[-1][-1][-1]):
                with self.subTest(key=key, text=text), self.assertRaises(ValueError):
                    panel(**{key: np.array([text])})

    def test_seeded_four_edges_and_relation_restoration(self):
        info, data = panel()
        self.assertEqual(info["seeds"], [931601, 931602])
        index = data["index"]
        eq(index, d.focus.edges(931601))
        eq(index, index[::4].repeat(4, axis=0))
        for edges in index[::4]:
            self.assertEqual(
                {tuple(sorted(edge)) for edge in edges},
                {(0, 1), (0, 2), (1, 3), (2, 3)},
            )
        labels = d.focus.labels(index)
        eq(labels[::4], index[::4] < 2)
        eq(labels[2::4], index[2::4] % 2 == 0)
        eq(labels[::2], labels[1::2])
        changed = (labels[..., 0] != labels[..., 1]).reshape(16, 2, 2, 4)
        eq(changed.sum(axis=1), 1)
        eq(changed.sum(axis=3), 2)
        for key, value in d.focus.experience(931602).items():
            eq(data[key], value)
        clean, corrupt, restored = data["right"]
        eq(clean, restored)
        eq(clean[..., 0], corrupt[..., 0])
        flips = (clean[..., 1] != corrupt[..., 1]).reshape(2, 2, 8, 4, 2)
        eq(flips.sum(axis=2), 4)


class WeightedRidge(unittest.TestCase):
    def test_projection_stays_within_one_question_across_both_sources(self):
        impulse = np.zeros(256)
        impulse[128 + 4 * 13 + 1] = 8
        expected = 2 * impulse
        for start in (4 * 13, 128 + 4 * 13):
            expected[start : start + 4] -= 1
        eq(transform(impulse), expected)
        means = np.tile(np.repeat(np.arange(32), 4), 2)
        eq(
            transform(np.column_stack((means, impulse))),
            np.column_stack((means, expected)),
        )
        with self.assertRaises(ValueError):
            transform(impulse[:-1])

    def test_language_specific_fit_matches_small_weighted_normal_equations(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(2, 64, 4, 5))
        x[:, :, :, -1] = 7
        x[:, 1::2] += 50
        labels = rng.integers(2, size=(64, 4, 2))
        labels[1::4] = 1
        heads = fit(x, labels, "shared")
        # Solve in feature space, weighting each eight-row residual by I+3(I-P).
        weight = np.eye(8) + 3 * (np.eye(8) - np.ones((8, 8)) / 8)
        for lang in range(2):
            a = x[:, lang::2].transpose(1, 2, 0, 3).reshape(32, 8, 5)
            y = 2.0 * labels[lang::2].reshape(32, 8) - 1
            loc, sd = a.mean(axis=(0, 1)), a.std(axis=(0, 1))
            sd[-1] = 1
            z = (a - loc) / sd
            lhs = 0.2 * 5 * np.eye(5)
            rhs = np.zeros(5)
            for group, target in zip(z, y - y.mean(), strict=True):
                lhs += group.T @ weight @ group
                rhs += group.T @ weight @ target
            expected = np.linalg.solve(lhs, rhs)
            for key, value in (
                ("loc", loc),
                ("sd", sd),
                ("bias", y.mean()),
                ("w", expected),
            ):
                np.testing.assert_allclose(
                    heads["shared_" + key][lang], value, atol=1e-11, rtol=1e-11
                )
        x[:, 1::2] *= -2
        labels[1::2] ^= 1
        altered = fit(x, labels, "shared")
        for key in heads:
            eq(altered[key][0], heads[key][0])
