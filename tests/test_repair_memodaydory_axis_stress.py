"""Synthetic acceptance and rejection cases for conditional-exit sensitivity."""

import unittest

import numpy as np
import rtm_repair_memodaydory_axis_stress as study


def fixture():
    z = -np.ones((273, 4))
    o = np.zeros((273, 4, 2))
    o[:, 3] = 1
    p = np.zeros_like(z)
    p[:, :2] = 1
    p[1, 0] = 0
    p[3, 1] = -1
    raw = study.routing.routes(z, o, p)
    manifest = np.tile(
        np.array([[-1, -2]] + [[g, k] for g in range(16) for k in range(-1, 16)]),
        (3, 1, 1),
    )
    choices = raw["choices"]
    fallback = np.ones((2, 4, 2), bool)
    fallback[0, 0, 1] = False
    raw.update(
        ref=np.zeros((4, 6), np.int64),
        manifest=manifest,
        restored=np.isin(manifest[..., 1], [-2, 0]),
        pred=np.where(choices[None], raw["early"][0], fallback[:, None]),
        work=(8 * 43 + 9 * (~choices).sum((1, 2)))[:, None],
    )
    return raw, np.ones((4, 2), bool)


class AxisStress(unittest.TestCase):
    def test_abstention_and_conflict_are_distinct(self):
        raw, yes = fixture()
        score = study.evaluate(raw, yes)
        self.assertTrue(score["retention"])
        self.assertFalse(score["sameAsUnfiltered"])
        self.assertEqual(score["additionalPairs"], [0, 2, 1, 0])
        self.assertEqual(score["hits"], [[7, 8, 8, 7], [8, 8, 8, 8]])
        self.assertEqual(score["both"], [[3, 4, 4, 3], [4, 4, 4, 4]])
        self.assertEqual(score["tokenLayers"], [398, 362, 380, 398])
        a, b = score["pairs"]
        self.assertEqual(a["delete"]["abstain"], 1)
        self.assertEqual(a["delete"]["conflict"], 0)
        self.assertEqual(b["change"]["oppositeGroups"], [0])
        self.assertEqual(b["change"]["variants"], 240)
        self.assertEqual(b["change"]["pairRead"], 240)

    def test_a_loss_in_either_fallback_rejects(self):
        raw, yes = fixture()
        raw["pred"][1, 2, 1, 0] = False
        score = study.evaluate(raw, yes)
        self.assertFalse(score["retention"])
        self.assertEqual(score["lost"][1][2], 1)

    def test_same_as_unfiltered(self):
        raw, yes = fixture()
        raw["early"][3, 1] = True
        raw["choices"][2] = raw["choices"][1]
        raw["work"][2] = raw["work"][1]
        raw["choices"][3, 1] = True
        raw["work"][3] = raw["work"][2] + 18
        self.assertTrue(study.evaluate(raw, yes)["sameAsUnfiltered"])

    def test_wrong_restoration_fails(self):
        raw, yes = fixture()
        raw["early"][2, 0, 0] = False
        with self.assertRaisesRegex(ArithmeticError, "restoration"):
            study.evaluate(raw, yes)

    def test_policies_must_be_nested_and_paired(self):
        for side in (0, slice(None)):
            raw, yes = fixture()
            raw["choices"][3, 1, side] = True
            with self.assertRaisesRegex(ArithmeticError, "coverage"):
                study.evaluate(raw, yes)
