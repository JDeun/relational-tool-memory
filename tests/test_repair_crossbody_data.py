"""R6672 inputs and archive checks without a reader or scoring pass."""

import re
import unittest
from collections import Counter

import numpy as np
import rtm_repair_crossbody_data as data
import rtm_repair_focus_tools as tools
import rtm_repair_replica_data as replica
from rtm_repair_crossbody_novel import NOVEL
from rtm_repair_crossbody_options import HISTORY
from rtm_repair_crossbody_ordinary import GENERAL
from rtm_repair_orderprobe_options import ASK


def displays(question, options):
    return [f"{question}\nA. {a}\nB. {b}\nAnswer:" for a, b in (options, options[::-1])]


# Recover the first feature independently from words in the new ticket.
TERMS = (
    ("shortest path|최단", "degree|차수"),
    ("HTML|웹 태그", "newline|개행"),
    ("capitalization|대문자", "integer|정수"),
    ("representation|문자열", "equality|일치하는지"),
    ("number beside|번호", "styles|서식"),
    ("polynomial|다항식", "derivative|도함수"),
)


class CrossbodyInputsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = data.io.load(replica.DEST, data.PINS[6587])
        cls.inputs = data.io.load(data.DEST, data.PINS[6672])

    def test_stored_packet_is_reproducible_without_answers(self):
        meta, generated = data.report()
        self.assertEqual(meta["run"], 6672)
        self.assertEqual(tuple(meta["conditions"]), (2, 4, 5, 6))
        self.assertEqual(meta["sampleSeed"], 667202)
        self.assertEqual(
            set(self.inputs),
            {
                "family",
                "language",
                "full",
                "prefix",
                "defer",
                "question",
                "locale",
                "row",
                "ask",
                "time",
                "history",
            },
        )
        self.assertEqual(set(self.inputs), set(generated))
        for key, value in generated.items():
            np.testing.assert_array_equal(value, self.inputs[key], err_msg=key)

    def test_semantic_slots_preserve_old_priority_and_mention_order(self):
        z = self.inputs
        lookup = {
            text: (f, lang, first, priority)
            for lang, collection in enumerate((replica.EN, replica.KO))
            for f, groups in enumerate(collection)
            for first, pair in enumerate(groups)
            for priority, text in enumerate(pair)
        }
        actual = Counter()
        for i, old in enumerate(self.old["current"]):
            root = old[0].splitlines()[0]
            f, lang, first, priority = lookup[root.split(" update. ", 1)[1]]
            self.assertEqual((z["family"][i], z["language"][i]), (f, lang))
            lead = z["prefix"][i].splitlines()[0]
            self.assertTrue(lead.startswith(tools.FAMILIES[f] + " update. "))
            note = lead.split(" update. ", 1)[1]
            self.assertNotIn(note, lookup)
            self.assertEqual(bool(re.search("[가-힣]", note)), lang)
            mentions = [re.search(t, note) for t in TERMS[f]]
            self.assertTrue(all(mentions), note)
            actual_first = int(mentions[1].start() < mentions[0].start())
            cues = (
                (" before ", " after "),
                ("점심 식사 전에", "점심 식사 후에"),
                ("고 나서", "기 전에"),
            )
            positions = [
                (note.index(cue), later)
                for group in cues
                for later, cue in enumerate(group)
                if cue in note
            ]
            self.assertTrue(positions, note)
            actual_priority = actual_first ^ min(positions)[1]
            self.assertEqual((actual_first, actual_priority), (first, priority), note)
            actual[f, lang, actual_first, actual_priority] += 1
            np.testing.assert_array_equal(
                z["defer"][i],
                displays(
                    lead + "\nWhich behavior should the team check later?",
                    tools.DESCRIPTIONS[f],
                ),
            )
        self.assertEqual(actual, Counter(np.ndindex(6, 2, 2, 2)))

    def test_crossing_and_two_display_orders(self):
        z = self.inputs
        self.assertEqual(z["full"].shape, (1752, 2))
        self.assertEqual(z["prefix"].shape, (1752,))
        self.assertEqual(z["ask"].shape, (2, 96, 2))
        self.assertEqual(len(set(z["prefix"])), 1752)
        self.assertEqual(len(set(z["full"].flat) | set(z["defer"].flat)), 3600)
        self.assertEqual(len(set(z["question"])), 96)
        by_language = [
            (*data.prev.BLOCKS[1][l], *data.prev.BLOCKS[2][l], *NOVEL[l])
            for l in (0, 1)
        ]
        prior = set(data.io.load(data.prev.DEST, data.PINS[6655])["question"])
        self.assertTrue(set(np.asarray(NOVEL).flat).isdisjoint(prior))
        counts = Counter()
        for style, role, ticket in np.ndindex(18, 2, 48):
            ix = (style * 2 + role) * 48 + ticket
            f, lang = z["family"][ticket], z["language"][ticket]
            sentence = by_language[lang][style][role]
            lead = z["defer"][ticket, 0].splitlines()[0]
            q = f"{lead}\n{sentence}"
            self.assertEqual(z["prefix"][ix], q + "\n")
            np.testing.assert_array_equal(
                z["full"][ix], displays(q, tools.DESCRIPTIONS[f])
            )
            self.assertEqual(z["row"][ix], 36 * lang + 2 * style + role)
            self.assertEqual(z["question"][z["row"][ix]], sentence)
            counts[lang, style, role, f] += 1
        self.assertEqual(counts, {key: 4 for key in np.ndindex(2, 18, 2, 6)})
        for i, text in enumerate(z["question"]):
            lang = int(bool(re.search("[가-힣]", text)))
            self.assertEqual(z["locale"][i], lang)
            for k, prompts in enumerate((ASK, HISTORY)):
                prompt, yes, no = prompts[lang]
                np.testing.assert_array_equal(
                    z["ask"][k, i], displays(f"{prompt}\n{text}", (yes, no))
                )
        for question in z["prefix"]:
            self.assertNotRegex(question, r"(?im)^\s*(?:A\. |B\. |Answer:)")

    def test_ordinary_controls_only_show_the_current_question(self):
        z = self.inputs
        training = data.io.load(replica.earlier.DEST, data.PINS[6563])
        old = {
            x.splitlines()[0].casefold()
            for a in (training, self.old)
            for x in a["ordinary"].flat
        }
        self.assertEqual(len(GENERAL), 24)
        for i, (q, correct, distractor) in enumerate(GENERAL):
            self.assertNotIn(q.casefold(), old)
            self.assertNotEqual(correct, distractor)
            self.assertEqual(bool(re.search("[가-힣]", q)), i >= 12)
            self.assertEqual(z["prefix"][1728 + i], q + "\n")
            self.assertEqual(z["row"][1728 + i], 72 + i)
            self.assertEqual(z["question"][i + 72], q)
            np.testing.assert_array_equal(
                z["full"][1728 + i], displays(q, (correct, distractor))
            )
            for probe in z["ask"][:, 72 + i].flat:
                self.assertEqual(probe.splitlines()[1], q)
        # These controls ask about the words on the page, including when event
        # order and mention order disagree. No earlier result is required.
        self.assertEqual(
            [x[1] for x in GENERAL[8:12]], ["coffee", "kite", "blue", "cave"]
        )
        self.assertEqual(
            [x[1] for x in GENERAL[20:]], ["비가 그침", "모래", "장미", "김밥"]
        )

    def test_one_random_visit_per_ticket_and_exact_acquired_evidence(self):
        z = self.inputs
        stream = data.io.load(replica.file(6591, "trust"), data.PINS[6591])
        parts = data.io.load(
            data.io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
            data.PINS[6412],
        )["part"]
        self.assertEqual(z["time"].shape, (4, 2, 16, 48))
        self.assertEqual(z["history"].shape, (2, 48, 4, 2, 16, 2, 2))
        expected = np.empty_like(z["history"])
        rng = np.random.default_rng(667202)
        for c, g, path in np.ndindex(4, 2, 16):
            key = (2, 4, 5, 6)[c], g, path
            tickets = stream["ticket"][key]
            times = z["time"][c, g, path]
            self.assertEqual(len(set(times)), 48)
            for ticket, time in enumerate(times):
                visits = np.flatnonzero(tickets == ticket)
                self.assertEqual(len(visits), 15)
                self.assertEqual(time, visits[rng.integers(15)])
                observed = stream["observed"][(*key, time)]
                for model in (0, 1):
                    trust = stream["weight"][model, *key, time]
                    expected[model, ticket, c, g, path] = (
                        parts[observed] * trust[:, None]
                    )
        np.testing.assert_array_equal(z["history"], expected)

    def test_selection_rejects_invalid_time_keys(self):
        tickets = np.tile(np.arange(48), (4, 2, 16, 15))
        for item in (tickets.astype(float), tickets[..., :-1]):
            with self.assertRaises(ValueError):
                data.select(item, 667202)
        tickets[2, 1, 3, 6] = 7
        with self.assertRaises(ValueError):
            data.select(tickets, 667202)


if __name__ == "__main__":
    unittest.main()
