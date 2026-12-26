"""Invariants of the frozen bilingual transfer panel and crossed reader effects."""

import json
import unittest

import numpy as np
import rtm_repair_memodaytransferpair_data as m
from rtm_repair_memodaytransferpair_archive import ROWS as ARCHIVE
from rtm_repair_memodaytransferpair_camp import ROWS as CAMP

eq = np.testing.assert_array_equal


class TransferInputs(unittest.TestCase):
    def test_seeded_panel_matches_published_inputs(self):
        meta, rebuilt = m.report()
        self.assertEqual(meta["seeds"], [932301, 932302])
        self.assertEqual(meta["sources"], [m.PINS[9267], m.PINS[9316]])
        bank = m.read(9323)
        self.assertEqual(set(bank), {"index", "left", "right", "questions", "reports"})
        for key in bank:
            eq(bank[key], rebuilt[key])
        eq(bank["index"], m.focus.edges(932301))
        for key, expected in m.focus.experience(932302).items():
            eq(bank[key], expected)
        for edges in bank["index"]:
            self.assertEqual(
                {tuple(sorted(edge)) for edge in edges},
                {(0, 1), (0, 2), (1, 3), (2, 3)},
            )

    def test_language_slots_and_independent_clauses(self):
        self.assertEqual((len(ARCHIVE), len(CAMP)), (8, 8))
        rows = np.asarray(ARCHIVE + CAMP)
        self.assertEqual(rows.shape, (16, 2, 6))
        texts = set(rows.flat)
        self.assertEqual(len(texts), 192)
        for old in (m.focus.read(9267), m.fresh.read(9316)):
            for key, values in old.items():
                if key.endswith(("questions", "reports")):
                    self.assertTrue(texts.isdisjoint(values.flat))
        bank = m.read(9323)
        for context, pair in enumerate(rows):
            for lang, (q1, q2, *reports) in enumerate(pair):
                with self.subTest(context=context, language=lang):
                    slot = 4 * context + lang
                    eq(bank["questions"][[slot, slot + 2]], [q1, q2])
                    eq(bank["reports"][[slot, slot + 2]], [reports, reports])
                    clauses = [s.removesuffix(".").split(". ") for s in reports]
                    if context % 2:
                        clauses = [parts[::-1] for parts in clauses]
                    (a, b), yn, ny, (c, d) = clauses
                    self.assertNotEqual(a, c)
                    self.assertNotEqual(b, d)
                    self.assertEqual(yn, [a, d])
                    self.assertEqual(ny, [c, b])


class TransferEffects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = m.read(9326)
        cls.summary = m.read(9327)
        index = m.read(9323)["index"]
        source = cls.policy["direction"][0, ..., None] > 0
        cls.selected = np.where(source, index[..., 0], index[..., 1])

    def test_frozen_heads_and_restored_predictions(self):
        meta = json.loads(m.file(9326, "policy").read_text())
        self.assertTrue({m.PINS[9269], m.PINS[9311]}.issubset(meta["sources"]))
        self.assertNotIn(m.PINS[9317], meta["sources"])
        eq(m.ARMS, (*m.focus.ARMS, "hz", "zh"))
        scores, pred = self.policy["scores"], self.policy["pred"]
        for array, dtype in ((scores, np.float64), (pred, np.int8)):
            self.assertEqual(array.shape, (2, 3, 12, 2, 64, 4))
            self.assertEqual(array.dtype, dtype)
            eq(array[:, 0], array[:, 2])
        eq(pred, scores > 0)
        direction = self.policy["direction"]
        self.assertEqual(direction.shape, (3, 2, 64))
        eq(direction[:, 0], -direction[:, 1])
        eq(direction[0], direction[2])
        switches = direction[0] != direction[1]
        eq(switches.reshape(2, 2, 8, 4).sum(axis=2), 4)

    def test_clean_targets_are_fixed_even_during_corruption(self):
        q1 = (np.arange(64) % 4 < 2)[:, None]
        truth = np.where(q1, self.selected < 2, self.selected % 2 == 0)
        correct = self.policy["pred"] == truth
        s = self.summary
        eq(s["hits"], correct.sum(axis=(-3, -2, -1)))
        eq(s["hits"], s["agree"] + s["conflict"])
        eq(s["conflict"], 128 + 2 * s["both"] - s["different"])
        joint = correct.reshape(2, 3, 12, 2, 16, 2, 2, 4).all(axis=(3, 5))
        eq(s["joint"], joint.sum(axis=(-3, -2, -1)))

    def test_partner_changes_are_grouped_by_slot_and_selected_report(self):
        keys = (4 * np.arange(64)[:, None] + self.selected).ravel()
        eq(np.sort(keys), np.repeat(np.arange(256), 2))
        for column, arm in enumerate((0, 10)):
            pred = self.policy["pred"][:, 0, arm].reshape(2, 512)
            ordered = pred[:, keys.argsort()]
            flips = (ordered[:, ::2] != ordered[:, 1::2]).sum(axis=1)
            eq(self.summary["flips"][:, column], flips)
        eq(self.summary["flips"][:, 1], 0)

    def test_crossed_contrasts_and_signed_replacement_limit(self):
        s = self.summary
        hits = s["hits"][:, 0]
        hh, hz, zh, zz = hits[:, [0, 10, 11, 7]].T
        corrupt = s["hits"][:, 1]
        effects = s["effect"]
        eq(effects[:, 0], hz - zz)
        eq(effects[:, 1], hh - hz)
        eq(effects[:, 2], zh - zz)
        eq(effects[:, 3], hh - zh)
        eq(effects[:, 4], effects[:, 1] - effects[:, 2])
        eq(effects[:, 4], effects[:, 3] - effects[:, 0])
        eq(effects[:, 5:8], hz[:, None] - hits[:, [6, 8, 9]])
        eq(effects[:, 8], corrupt[:, 10] - corrupt[:, 0])
        bounds = s["bounds"]
        self.assertEqual(bounds.shape, (2, 9, 2))
        eq(bounds[:, 1], s["ci"][:, 10])
        eq(s["trainGain"], s["stable"] & (effects[:, 0] >= 8) & (bounds[:, 0, 0] > 0))
        loss_ok = (effects[:, 1] <= 4) & (bounds[:, 1, 1] <= 4)
        eq(s["replace"], s["stable"] & loss_ok & (s["flips"][:, 1] == 0))
        eq(s["safe"], s["replace"] & (effects[:, 8] >= -4))
        eq(s["internal"], s["candidate"] & (effects[:, 1] >= 8) & (bounds[:, 1, 0] > 0))
        beats_controls = (effects[:, 5:8] >= 8) & (bounds[:, 5:8, 0] > 0)
        paired = (s["both"][:, 0, 10] >= 80) & (s["joint"][:, 0, 10] >= 64)
        eq(
            s["practical"],
            s["safe"] & s["trainGain"] & beats_controls.all(axis=1) & paired,
        )
