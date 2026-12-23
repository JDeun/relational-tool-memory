"""Check teach notices against the ten previous tests with and without names."""

import re
import unittest
from collections import Counter

import rtm_repair_memodayanchor_text as anchor
import rtm_repair_memodaycontext_text as context
import rtm_repair_memodaydual_text as dual
import rtm_repair_memodaygain_text as gain
import rtm_repair_memodaykeys_text as keys
import rtm_repair_memodayrank_text as rank
import rtm_repair_memodayreuse_text as reuse
import rtm_repair_memodayscope_text as scope
import rtm_repair_memodayselect_text as select
import rtm_repair_memodaystop_text as stop
from rtm_repair_memodayanchor_names import normalize
from rtm_repair_memodayteach_text import _TEST, _TRAIN, bank, places


def clean(s):
    return re.sub(r"\W+", "", s.casefold())


class TestTeachText(unittest.TestCase):
    def test_train_and_new_regions(self):
        self.assertIs(_TRAIN, stop._TRAIN)
        self.assertEqual(bank("train"), scope.bank("train"))
        self.assertEqual(places("train"), scope.places("train"))
        self.assertEqual(bank(), bank("test"))
        self.assertEqual(places(), places("test"))
        self.assertEqual(len(_TEST), 32)
        previous = (
            _TRAIN
            + context._TEST
            + anchor._TEST
            + dual._TEST
            + keys._TEST
            + reuse._TEST
            + scope._TEST
            + rank._TEST
            + select._TEST
            + gain._TEST
            + stop._TEST
        )
        products = [
            "ukulele",
            "avocado",
            "pump",
            "thimble",
            "cleat",
            "whisk",
            "napkin",
            "stool",
            "tambourine",
            "magnet",
            "microphone",
            "leash",
            "zipper",
            "grape",
            "chime",
            "wreath",
            "ribbon",
            "puzzle",
            "stencil",
            "ladder",
            "racket",
            "sundial",
            "bracelet",
            "cassette",
            "helmet",
            "buckle",
            "skateboard",
            "soldering",
            "funnel",
            "rolling",
            "clamp",
            "anvil",
        ]
        self.assertEqual(len(set(products)), 32)
        earlier_text = " ".join(row[2].casefold() for row in previous)
        for item, row in zip(products, _TEST, strict=True):
            pattern = r"\b" + item + r"(?:es|s)?\b"
            self.assertRegex(row[2].casefold(), pattern)
            self.assertNotRegex(earlier_text, pattern)
        for lang in range(2):
            earlier = {name.casefold() for row in previous for name in row[lang]}
            new = {name.casefold() for row in _TEST for name in row[lang]}
            self.assertEqual(len(new), 64)
            for name in new:
                self.assertRegex(name, r"^[가-힣]{3}$" if lang else r"^[a-z]+$")
                for other in (new - {name}) | earlier:
                    self.assertNotIn(name, other)
                    self.assertNotIn(other, name)
        for fn in (bank, places):
            with self.assertRaises(ValueError):
                fn("valid")

    def test_no_candidate_duration_in_text(self):
        duration = re.compile(
            r"\d|\b(?:one|two|three|four|five|six|seven|eight)[ -]days?\b"
            r"|하루|이틀|사흘|나흘|닷새|엿새|이레|여드레|(?:^|\s)[일이삼사오육칠팔]\s*일",
            re.IGNORECASE,
        )
        for text in bank():
            self.assertNotRegex(text, duration)

    def test_order_roles_and_particles(self):
        texts, pairs = bank(), places()
        self.assertEqual((len(texts), len(pairs)), (256, 256))
        first = 0
        for idx, family in enumerate(_TEST):
            earlier = family[2].index("{keep}") < family[2].index("{normal}")
            first += earlier
            for lang, (requested, other) in enumerate(
                (("Requested Region", "Other Region"), ("대상 지역", "다른 지역"))
            ):
                names, clause = family[lang], family[lang + 2]
                if lang:
                    # Each suffix is grammatical after a name ending either way,
                    # as well as the normalized role ending in 지역.
                    for suffix in re.findall(r"}(\S*)", clause):
                        self.assertIn(
                            suffix,
                            {"행", "행은", "행에", "행에만", "행에는", "에", "까지"},
                        )
                self.assertEqual(
                    clause.index("{keep}") < clause.index("{normal}"), earlier
                )
                self.assertLess(
                    max(clause.index("{keep}"), clause.index("{normal}")),
                    clause.index("{target}"),
                )
                start = idx * 8 + 4 * lang
                views = []
                for keep in (0, 1):
                    for target in (0, 1):
                        pos = start + 2 * keep + target
                        text = texts[pos]
                        self.assertEqual(pairs[pos], tuple(sorted(names)))
                        self.assertEqual(
                            text,
                            clause.format(
                                keep=names[keep],
                                normal=names[1 - keep],
                                target=names[target],
                            ),
                        )
                        self.assertEqual(text.count(names[target]), 2)
                        self.assertEqual(text.count(names[1 - target]), 1)
                        self.assertNotRegex(text, r"[{}\d\n]")
                        self.assertLess(len(text), 220)
                        view = normalize(text, pairs[pos])
                        for reversed_roles, marked in enumerate(view):
                            chosen = (keep == target) ^ bool(reversed_roles)
                            self.assertEqual(
                                marked,
                                clause.format(
                                    keep=requested if chosen else other,
                                    normal=other if chosen else requested,
                                    target=requested,
                                ),
                            )
                        views.append(view)
                self.assertEqual(
                    views, [views[0], views[0][::-1], views[0][::-1], views[0]]
                )
        self.assertEqual(first, 16)

    def test_fresh_even_after_normalization(self):
        texts = {clean(t) for t in bank()}
        self.assertEqual(len(texts), 256)
        views = Counter(
            clean(normalize(t, p)[0]) for t, p in zip(bank(), places(), strict=True)
        )
        self.assertEqual(len(views), 128)
        self.assertEqual(set(views.values()), {2})
        for module, split in (
            (keys, "train"),
            (context, "test"),
            (anchor, "test"),
            (dual, "test"),
            (keys, "test"),
            (reuse, "test"),
            (scope, "test"),
            (rank, "test"),
            (select, "test"),
            (gain, "test"),
            (stop, "test"),
        ):
            previous = module.bank(split)
            prior_places = (
                [
                    row[lang]
                    for row in context._TEST
                    for lang in (0, 1)
                    for _ in range(4)
                ]
                if module is context
                else module.places(split)
            )
            for t, p in zip(previous, prior_places, strict=True):
                self.assertNotIn(clean(t), texts)
                for marked in normalize(t, p):
                    self.assertNotIn(clean(marked), views)
