"""Structural checks for the two bilingual text-only slope panels."""

import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_slope_prepare as panel
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_mistake_prepare import materialize

TOOLS = (
    ("API", "API"),
    ("MCP", "MCP"),
    ("library", "라이브러리"),
    ("framework", "프레임워크"),
)
UNITS = {"h": (60, "min"), "min": (60, "s"), "s": (1000, "ms"), "m": (100, "cm")}
WORDS = (
    (
        (("Porto", "Riga", "Lisbon"), ("포르투", "리가", "리스본")),
        (("carbon fiber", "aluminum", "cedar"), ("탄소 섬유", "알루미늄", "삼나무")),
        (("bassoon", "oboe", "bassoon"), ("바순", "오보에", "바순")),
        (("Danish", "Swedish", "Italian"), ("덴마크어", "스웨덴어", "이탈리아어")),
        (("slate", "marble", "granite"), ("점판암", "대리석", "화강암")),
        (("cardiology", "neurology", "cardiology"), ("심장내과", "신경과", "심장내과")),
        (("north", "west", "north"), ("북문", "서문", "북문")),
        (("parsnips", "carrots", "parsnips"), ("파스닙", "당근", "파스닙")),
    ),
    (
        (("Linden", "Briar", "Linden"), ("린덴", "브라이어", "린덴")),
        (("falcon", "lynx", "falcon"), ("매", "스라소니", "매")),
        (("ripple", "swirl", "glow"), ("물결", "소용돌이", "발광")),
        (("Venus", "Mars", "Titan"), ("금성", "화성", "타이탄")),
        (("Russian", "Romanian", "Greek"), ("러시아어", "루마니아어", "그리스어")),
        (("rubber", "asphalt", "rubber"), ("고무", "아스팔트", "고무")),
        (("heron", "crane", "heron"), ("왜가리", "두루미", "왜가리")),
        (("cobalt", "amber", "coral"), ("코발트", "호박색", "산호색")),
    ),
)
CODES = ([7, 1, 3, 4, 2, 5, 6, 0], [7, 4, 3, 6, 0, 1, 2, 5])
VALUES = (
    [
        (494, 494),
        (901, 899),
        (360, 359),
        (7986, 7986),
        (1202, 1200),
        (554, 555),
        (6985, 6984),
        (721, 720),
    ],
    [
        (646, 646),
        (984, 984),
        (9000, 8999),
        (438, 437),
        (781, 780),
        (401, 399),
        (10002, 10000),
        (737, 738),
    ],
)


def quantity(sentence):
    (digits,) = re.findall(r"[0-9]+", sentence)
    (unit,) = re.findall(r"[1-9][0-9]* (min|ms|cm|s|h|m)(?![A-Za-z])", sentence)
    return int(digits), unit


def answer(question, report, word, lang):
    (current,) = [s for s in report.split(". ") if ("current", "현재")[lang] in s]
    if not re.search(r"[0-9]", question):
        return word in current
    threshold, unit = quantity(question)
    factor, expected = UNITS[unit]
    number, given = quantity(current)
    if given != expected:
        raise ValueError("Wrong dimension")
    return (
        number > threshold * factor
        if ("more than", "초과")[lang] in question
        else number < threshold * factor
    )


def export(i):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with patch.object(panel, "targets", side_effect=AssertionError):
            panel.prepare(folder, i)
        (path,) = folder.iterdir()
        assert path.name == "questions.npz"
        with np.load(path, allow_pickle=False) as f:
            assert f.files == ["text"]
            return path.read_bytes(), f["text"]


class SlopePanels(unittest.TestCase):
    def test_disjoint_and_protected(self):
        old = panel._prior_panels()
        self.assertEqual(len(old), 21)
        for i in range(2):
            rows = panel.checked_rows(i)
            self.assertEqual(rows.shape, (8, 2, 6))
            items = _sentences(rows)
            self.assertEqual(len(items), 96)
            other = panel.checked_rows(1 - i)
            for retired in (*old, other):
                self.assertTrue(items.isdisjoint(_sentences(retired)))
            for retired in (old[-1], other):
                dirty = rows.astype(object)
                dirty[0, 0, 0] = "  " + retired[0][0][0].upper()
                panels = list(panel.PANELS)
                panels[i] = dirty.tolist()
                with (
                    patch.object(panel, "PANELS", panels),
                    self.assertRaises(ValueError),
                ):
                    panel.checked_rows(i)
        for i in (-1, 2, False, "0"):
            with self.assertRaises(ValueError):
                panel.checked_rows(i)

    def test_all_four_reports_and_fixed_old_value(self):
        for i in range(2):
            dimensions, families, stale = Counter(), Counter(), Counter()
            for j, context in enumerate(panel.checked_rows(i)):
                translated = []
                for lang, (q0, q1, *reports) in enumerate(context):
                    yes, no, old = WORDS[i][j][lang]
                    less, more = (("less than", "more than"), ("미만", "초과"))[lang]
                    self.assertIn(TOOLS[j // 2][lang], q0)
                    self.assertEqual(q0.count(less) + q0.count(more), 1)
                    self.assertIn(yes, q1)
                    self.assertNotIn(no, q1)
                    self.assertNotRegex(q1, r"[0-9]")
                    for q in (q0, q1):
                        self.assertIn(("current", "현재")[lang], q)
                        self.assertTrue(q.endswith("?"))
                    history, forms, values = set(), set(), []
                    for k, report in enumerate(reports):
                        (current,) = [
                            s
                            for s in report.split(". ")
                            if ("current", "현재")[lang] in s
                        ]
                        (past,) = [s for s in report.split(". ") if s != current]
                        self.assertIn(old, past)
                        self.assertNotRegex(past, r"[0-9]")
                        self.assertRegex(past, ("old|previous", "이전")[lang])
                        history.add(past)
                        included, missing = (no, yes) if k % 2 else (yes, no)
                        self.assertIn(included, current)
                        self.assertNotIn(missing, current)
                        self.assertEqual(answer(q0, report, yes, lang), k < 2)
                        self.assertEqual(answer(q1, report, yes, lang), k % 2 == 0)
                        n, _ = quantity(report)
                        values.append(n)
                        forms.add(current.replace(included, "@").replace(str(n), "#"))
                    self.assertEqual(len(history), 1)
                    self.assertEqual(len(forms), 1)
                    self.assertEqual(values[::2], values[1::2])
                    translated.append((quantity(q0), more in q0, old == yes, values))
                self.assertEqual(*translated)
                (_, unit), greater, repeated, _ = translated[0]
                dimensions[unit, greater] += 1
                families[j // 2, greater] += 1
                stale[CODES[i][j] >= 4, repeated] += 1
            self.assertEqual(
                dimensions, Counter((u, g) for u in UNITS for g in (False, True))
            )
            self.assertEqual(
                families, Counter((f, g) for f in range(4) for g in (False, True))
            )
            self.assertEqual(
                stale,
                Counter({(x, y): 2 for x in (False, True) for y in (False, True)}),
            )

    def test_export_only_text_and_no_overwrite(self):
        self.assertEqual(panel.SEEDS, (984101, 984201))
        for i in range(2):
            raw, text = export(i)
            self.assertEqual(raw, export(i)[0])
            self.assertEqual(text.shape, (32, 3))
            self.assertEqual(text.dtype.kind, "U")
        with tempfile.TemporaryDirectory() as tmp:
            panel.prepare(tmp, 0)
            with self.assertRaises(FileExistsError):
                panel.prepare(tmp, 1)

    def test_post_marker_answers_and_shared_reports(self):
        for i, seed in enumerate(panel.SEEDS):
            rows = panel.checked_rows(i)
            code, layout = panel.design(seed)
            self.assertEqual(code.tolist(), CODES[i])
            self.assertEqual(sorted(layout.ravel()), list(range(32)))
            yes, conflict, english = panel.targets(seed)
            original = materialize(rows, seed)
            _, text = export(i)
            seen = {}
            for k, (question, *reports) in enumerate(text):
                j, rem = divmod(int(layout.flat[k]), 4)
                q, lang = divmod(rem, 2)
                self.assertEqual(question, rows[j, lang, q])
                self.assertEqual(english.flat[k], lang == 0)
                self.assertEqual(tuple(quantity(s)[0] for s in reports), VALUES[i][j])
                self.assertEqual(seen.setdefault((j, lang), reports), reports)
                expected = [
                    answer(question, s, WORDS[i][j][lang][0], lang) for s in reports
                ]
                self.assertEqual(yes.reshape(-1, 2)[k].tolist(), expected)
                self.assertEqual(conflict.flat[k], expected[0] != expected[1])
                marker = {1: 0, 2: 1, 5: 1, 6: 0}.get(code[j])
                for side, report in enumerate(reports):
                    before = original[k, side + 1]
                    if side == marker:
                        n, _ = quantity(before)
                        before = ("Report: ", "보고서: ")[lang] + before.replace(
                            str(n), str(n + 1)
                        )
                    self.assertEqual(report, before)
            self.assertEqual(len(seen), 16)

    def test_worker_masks_before_tokenization(self):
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
        for i in range(2):
            _, text = export(i)
            _, conflict, _ = panel.targets(panel.SEEDS[i])
            counts = np.zeros(5, dtype=int)
            for j, block in enumerate(text.reshape(8, 4, 3).tolist()):
                near, boundary = (m.numpy() for m in proximity(block))
                shared, flags = match(block).numpy(), signal(block).numpy()
                numeric = np.asarray([normalize(q) != q for q, _, _ in block])
                self.assertEqual(len(list(_questions(block))), 8)
                self.assertFalse((near & boundary).any())
                self.assertFalse(((near | boundary) & ~(flags & numeric)).any())
                np.testing.assert_array_equal(shared, ~flags & numeric)
                self.assertFalse((near & conflict[j]).any())
                self.assertFalse((boundary & ~conflict[j]).any())
                self.assertFalse((~flags & conflict[j]).any())
                counts += [
                    int(m.sum()) for m in (near, boundary, shared, flags, numeric)
                ]
            self.assertEqual(counts.tolist(), [4, 4, 4, 24, 16])
