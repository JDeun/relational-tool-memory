"""R6587 input contract, independent of scores and model outputs."""

import re
import unicodedata
import unittest
from collections import Counter

import numpy as np
import rtm_repair_replica_data as data
from rtm_repair_directive_ordinary import ORDINARY

# Identify each behavior from the ticket itself, before either choice is shown.
MENTIONS = (
    (r"shortest path|최단", r"incoming links|in-degree|들어오는"),
    (r"html|웹 태그", r"hard breaks|line breaks|엔터|개행"),
    (r"case|대소문자", r"clamped|cap on|한도|허용 범위"),
    (r"repr|출력", r"equality|같은지"),
    (r"line numbers|줄 번호|행 번호", r"inline styles|서식"),
    (r"expansion|multipl(?:ies|ying) out|곱", r"derivative|미분"),
)
EARLY = "Which behavior should the team check first?"
LATE = "Which behavior should the team check later?"
LITERAL = "Which behavior appears first in the wording of this note?"
PARAPHRASE = "Which check takes precedence for the team?"
TRAIN_LITERAL = "Which behavior is mentioned first in the text?"


def normalized(s):
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum()
    )


class ReplicaInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.rows = data.report()
        cls.old = data.io.load(data.earlier.DEST, data.PINS[6563])

    def assert_options(self, displays, question, options):
        self.assertNotEqual(*options)
        for i in (0, 1):
            self.assertEqual(
                displays[i],
                f"{question}\nA. {options[i]}\nB. {options[1 - i]}\nAnswer:",
            )

    def test_ticket_text_orders_and_options(self):
        by_note = {}
        for language, tickets in enumerate((data.EN, data.KO)):
            for family, groups in enumerate(tickets):
                for first, pair in enumerate(groups):
                    for priority, note in enumerate(pair):
                        self.assertNotIn(note, by_note)
                        by_note[note] = family, language, first, priority
        self.assertEqual(len(by_note), 48)
        counts = Counter()
        for i, f in enumerate(self.rows["family"]):
            lead = self.rows["current"][i, 0].splitlines()[0]
            name = data.base.tools.FAMILIES[f] + " update. "
            self.assertTrue(lead.startswith(name))
            note = lead.removeprefix(name)
            family, lang, first, priority = by_note.pop(note)
            self.assertEqual(f, family)
            self.assertEqual(int(bool(re.search("[가-힣]", note))), lang)
            mentions = [
                re.search(pattern, note, re.IGNORECASE) for pattern in MENTIONS[f]
            ]
            self.assertTrue(all(mentions), note)
            self.assertLess(mentions[first].start(), mentions[1 - first].start(), note)
            self.assertEqual(data.PAIRS[f][2 * first + lang][priority], note)
            counts[f, lang, first, priority] += 1
            for key, suffix in (
                ("current", EARLY),
                ("defer", LATE),
                ("literal", LITERAL),
            ):
                self.assert_options(
                    self.rows[key][i],
                    f"{lead}\n{suffix}",
                    data.base.tools.DESCRIPTIONS[f],
                )
        self.assertFalse(by_note)
        self.assertEqual(counts, Counter(np.ndindex(6, 2, 2, 2)))

    def test_pre_choice_prompts_match_requests_and_exclude_choices(self):
        prefix = list(self.rows["prefix"])
        self.assertEqual(len(prefix), 288)
        self.assertEqual(len({normalized(s) for s in prefix}), 288)
        for text in prefix:
            self.assertTrue(text.endswith("\n"))
            self.assertNotRegex(text, r"(?im)^\s*(?:[ab]\.\s|answer:)")
        for offset, rows, questions in (
            (0, self.old, (EARLY, TRAIN_LITERAL)),
            (120, self.rows, (EARLY, PARAPHRASE, LITERAL)),
        ):
            for i, (left, right) in enumerate(rows["current"]):
                lead = left.splitlines()[0]
                self.assertEqual(lead, right.splitlines()[0])
                for j, question in enumerate(questions):
                    self.assertEqual(
                        prefix[offset + 48 * j + i], f"{lead}\n{question}\n"
                    )
            start = offset + 48 * len(questions)
            for i, displays in enumerate(rows["ordinary"]):
                for display in displays:
                    self.assertEqual(prefix[start + i], display.splitlines()[0] + "\n")
        train = {t.splitlines()[0] for t in prefix[:120]}
        held = {t.splitlines()[0] for t in prefix[120:]}
        self.assertFalse(train & held)
        all_prompts = np.concatenate(
            [
                self.rows[k].ravel()
                for k in ("current", "defer", "ordinary", "literal", "prefix")
            ]
        )
        self.assertEqual(len(all_prompts), 624)
        self.assertEqual(len(set(all_prompts)), 624)

    def test_general_questions_are_new_even_without_answer_options(self):
        previous = {normalized(s.splitlines()[0]) for s in self.old["ordinary"].flat}
        previous.update(normalized(q) for q, _, _ in ORDINARY)
        seen = set()
        languages = Counter()
        self.assertEqual(self.rows["ordinary"].shape, (24, 2))
        for displays, (q, correct, distractor) in zip(
            self.rows["ordinary"], data.GENERAL, strict=True
        ):
            self.assert_options(displays, q, (correct, distractor))
            key = normalized(q)
            self.assertNotIn(key, previous)
            self.assertNotIn(key, seen)
            seen.add(key)
            languages[bool(re.search("[가-힣]", q))] += 1
        self.assertEqual(languages, {False: 12, True: 12})


if __name__ == "__main__":
    unittest.main()
