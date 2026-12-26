"""Audit the bilingual templates and their text-only export before any trial."""

import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_bridge_prepare as panel
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_mistake_prepare import materialize

TOOLS = (
    ("API", "API"),
    ("MCP", "MCP"),
    ("library", "라이브러리"),
    ("framework", "프레임워크"),
)
UNITS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
COMPARISONS = (("less than", "more than"), ("미만", "초과"))
WORDS = (
    (("acetate", "polyester"), ("아세테이트", "폴리에스터")),
    (("tin", "zinc"), ("주석", "아연")),
    (("pulsars", "quasars"), ("펄서", "퀘이사")),
    (("harpsichord", "clavichord"), ("하프시코드", "클라비코드")),
    (("chevron", "paisley"), ("셰브론", "페이즐리")),
    (("polyamide", "polycarbonate"), ("폴리아미드", "폴리카보네이트")),
    (("cartographer", "taxidermist"), ("지도 제작자", "박제사")),
    (("trilobite", "ammonite"), ("삼엽충", "암모나이트")),
)
# Hand-checked after adding the original one-unit marker to the selected side.
# Columns are the two quantities shown, then the numeric and category answer pairs.
CASES = (
    ((118, 122), "10", "11"),
    ((286, 287), "00", "01"),
    ((241, 240), "10", "00"),
    ((2002, 1998), "01", "00"),
    ((186, 186), "11", "01"),
    ((195, 194), "11", "10"),
    ((316, 316), "00", "10"),
    ((5000, 5001), "01", "11"),
)


def quantity(text):
    (number,) = re.findall(r"[0-9]+", text)
    (unit,) = re.findall(r"[1-9][0-9]* (min|ms|cm|s|h|m)(?![A-Za-z])", text)
    return int(number), unit


def export():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        panel.prepare(folder)
        (path,) = folder.iterdir()
        assert path.name == "questions.npz"
        with np.load(path, allow_pickle=False) as f:
            assert f.files == ["text"]
            return path.read_bytes(), f["text"]


class BridgePanel(unittest.TestCase):
    def test_disjoint(self):
        rows = panel.checked_rows()
        self.assertEqual(rows.shape, (8, 2, 6))
        texts = _sentences(rows)
        self.assertEqual(len(texts), 96)
        prior = panel._prior_panels()
        self.assertEqual(len(prior), 20)
        for retired in prior:
            self.assertTrue(texts.isdisjoint(_sentences(retired)))
        for retired in prior[-2:]:
            dirty = rows.astype(object)
            dirty[1, 0, 0] = "  " + retired[0][0][0].upper()
            with (
                patch.object(panel, "ROWS", dirty.tolist()),
                self.assertRaises(ValueError),
            ):
                panel.checked_rows()

    def test_translations_categories_and_dimensions(self):
        dimensions, families = Counter(), Counter()
        for i, context in enumerate(panel.checked_rows()):
            translated = []
            for lang, (numeric, category, *reports) in enumerate(context):
                self.assertIn(TOOLS[i // 2][lang], numeric)
                self.assertTrue(numeric.endswith("?") and category.endswith("?"))
                self.assertNotRegex(category, r"[0-9]")
                yes, no = WORDS[i][lang]
                self.assertIn(yes, category)
                self.assertNotIn(no, category)
                less, more = COMPARISONS[lang]
                self.assertEqual(numeric.count(less) + numeric.count(more), 1)
                greater = more in numeric
                threshold, unit = quantity(numeric)
                factor, reported = UNITS[unit]
                forms, values = set(), []
                for j, report in enumerate(reports):
                    n, u = quantity(report)
                    self.assertEqual(u, reported)
                    self.assertEqual(
                        n > threshold * factor if greater else n < threshold * factor,
                        j < 2,
                    )
                    included, absent = (no, yes) if j % 2 else (yes, no)
                    self.assertEqual(report.count(included), 1)
                    self.assertNotIn(absent, report)
                    forms.add(report.replace(included, "@").replace(str(n), "#"))
                    values.append(n)
                self.assertEqual(len(forms), 1)
                self.assertEqual(values[::2], values[1::2])
                translated.append((unit, greater, threshold, values))
            self.assertEqual(*translated)
            dimensions[translated[0][:2]] += 1
            families[i // 2, translated[0][1]] += 1
        self.assertEqual(
            dimensions, Counter((u, g) for u in UNITS for g in (False, True))
        )
        self.assertEqual(
            families, Counter((i, g) for i in range(4) for g in (False, True))
        )

    def test_export(self):
        first, text = export()
        self.assertEqual(export()[0], first)
        self.assertEqual(text.shape, (32, 3))
        self.assertEqual(text.dtype.kind, "U")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            panel.prepare(folder)
            with self.assertRaises(FileExistsError):
                panel.prepare(folder)

    def test_original_markers_and_hand_labels(self):
        self.assertEqual(panel.TEST, 981201)
        codes, layout = panel.design(panel.TEST)
        self.assertEqual(codes.tolist(), [2, 5, 0, 1, 7, 6, 4, 3])
        self.assertEqual(sorted(layout.ravel()), list(range(32)))
        yes, conflict, english = panel.targets(panel.TEST)
        rows = panel.checked_rows()
        original = materialize(rows, panel.TEST)
        _, text = export()
        seen = {}
        for k, (question, *reports) in enumerate(text):
            i, rem = divmod(int(layout.flat[k]), 4)
            q, lang = divmod(rem, 2)
            self.assertEqual(question, rows[i, lang, q])
            self.assertEqual(english.flat[k], lang == 0)
            self.assertEqual(seen.setdefault((i, lang), reports), reports)
            self.assertEqual(tuple(quantity(r)[0] for r in reports), CASES[i][0])
            expected = [c == "1" for c in CASES[i][1 + q]]
            self.assertEqual(yes.reshape(-1, 2)[k].tolist(), expected)
            self.assertEqual(conflict.flat[k], expected[0] != expected[1])
            side = {1: 0, 6: 0, 2: 1, 5: 1}.get(codes[i])
            for j, report in enumerate(reports):
                before = original[k, j + 1]
                if j == side:
                    n, _ = quantity(before)
                    before = ("Report: ", "보고서: ")[lang] + before.replace(
                        str(n), str(n + 1)
                    )
                self.assertEqual(report, before)
                if q:
                    self.assertEqual(WORDS[i][lang][0] in report, expected[j])
                else:
                    limit, unit = quantity(question)
                    limit *= UNITS[unit][0]
                    value, _ = quantity(report)
                    greater = COMPARISONS[lang][1] in question
                    self.assertEqual(
                        value > limit if greater else value < limit, expected[j]
                    )
                    if conflict.flat[k]:
                        self.assertLessEqual(abs(value - limit), 2)
        self.assertEqual(len(seen), 16)

    def test_worker_masks(self):
        try:
            from rtm_repair_memodaydory_digit_run import proximity
            from rtm_repair_memodaydory_equal_run import match
            from rtm_repair_memodaydory_formula_tokens import _questions
            from rtm_repair_memodaydory_toggle_model import signal
            from rtm_repair_memodaydory_unit_tokens import normalize
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                self.skipTest("requires torch")
            raise
        _, text = export()
        _, conflict, _ = panel.targets(panel.TEST)
        counts = np.zeros(6, dtype=int)
        for k, block in enumerate(text.reshape(8, 4, 3).tolist()):
            near, boundary = proximity(block)
            shared, active = match(block), signal(block)
            numeric = np.array([normalize(q) != q for q, _, _ in block])
            self.assertEqual(len(list(_questions(block))), 8)
            self.assertFalse(np.any(near.numpy() & conflict[k]))
            self.assertFalse(np.any(boundary.numpy() & ~conflict[k]))
            self.assertFalse(np.any(shared.numpy() & conflict[k]))
            self.assertFalse(np.any(~active.numpy() & conflict[k]))
            masks = (
                near,
                boundary,
                shared,
                active,
                numeric,
                active.numpy() & ~conflict[k],
            )
            counts += [int(mask.sum()) for mask in masks]
        self.assertEqual(counts.tolist(), [4, 4, 4, 24, 16, 8])
