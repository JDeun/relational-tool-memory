"""Synthetic 40-stage trace and independent scalar reconstruction of the edits."""

import unittest

import numpy as np
import rtm_repair_freshtrust_check as prior
from rtm_repair_farbank_check import _STAGED
from rtm_repair_followon_check import _measure, audit
from test_repair_freshtrust_check import _fixture


def _capture():
    data, base, _ = _fixture()
    old = prior.audit(data, base)
    raw = dict(base)
    rows = [
        *range(19),
        5,
        6,
        7,
        8,
        9,
        10,
        13,
        14,
        6,
        7,
        8,
        9,
        10,
        13,
        14,
        11,
        5,
        5,
        5,
        5,
        5,
    ]
    for key in _STAGED:
        raw[key] = base[key][rows]
    raw["lateDelta"][36] = raw["lateDot"][36] = 0
    raw["delta"][19:] = raw["dot"][19:] = 0
    bank = raw["bank"].astype(float)
    for stage in range(19, 40):
        if 27 <= stage <= 33:
            continue
        for i, display, slot in np.ndindex(128, 2, 4):
            tag = raw["labels"][stage, i, display, slot]
            if tag == 0:
                continue
            start = 8 * data["index"][i, 0] + 4 * data["index"][i, 1]
            r = data["order"][i, slot]
            before = raw["hidden"][i, display, slot].astype(float)
            power = np.sum(before**2)
            displacements = bank[start : start + 4, tag] - bank[start : start + 4, 0]
            change = bank[r, tag] - bank[r, 0]
            if stage != 37:
                change -= sum(displacements) / 4
            distance = np.linalg.norm(change)
            if distance > 0.1 * np.sqrt(power):
                change *= 0.1 * np.sqrt(power) / distance
            if stage != 38:
                change *= 1 - abs(raw["strength"][stage, i])
            moved = (before + change).astype("f") - before
            difference = bank[r, 1] - bank[r, 2]
            raw["delta"][stage, i, display, slot] = np.sqrt(np.sum(moved**2) / power)
            raw["dot"][stage, i, display, slot] = np.sum(moved * difference) / power
    # Absolute logits are intentionally independent of the original decisions.
    raw["logits"][19:] = 0
    raw["logits"][19:, :, 1, 0] = np.arange(21)[:, None] - 10
    raw["logits"][29, :3, 0, 0] = [1e-12, -1e-12, 1.1e-12]
    return data, raw, old


class FollowOn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.raw, cls.old = _capture()

    def test_all_stages_and_preserved_baseline(self):
        strength = self.raw["strength"].copy()
        first, errors, votes = audit(self.data, self.raw)
        self.assertEqual(len(first), len(self.old))
        for got, expected in zip(first, self.old, strict=True):
            np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(strength, self.raw["strength"])
        self.assertEqual(errors.shape, (4,))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(errors.max(), 1e-8)
        self.assertEqual(votes.shape, (21, 128))
        self.assertEqual(votes.dtype, np.int8)
        np.testing.assert_array_equal(votes[:10], 1)
        np.testing.assert_array_equal(votes[11:], -1)
        np.testing.assert_array_equal(votes[10, :4], [0, 0, 1, 0])

    def test_cap_precedes_gate_and_uses_actual_float32_edit(self):
        x = np.tile([0.0, 2.0], (4, 1))
        distance = np.full(4, 2.0)
        change = np.array([[3, 0], [0.1, 0], [0, 0], [0, 1e-9]])
        gate = np.array([0.5, 0.5, 1.0, 1.0])
        length, dot = _measure(x, distance, change, np.array([-2.0, 1.0]), gate)
        np.testing.assert_allclose(length, [0.05, 0.025, 0, 0])
        np.testing.assert_allclose(dot, [-0.05, -0.025, 0, 0])

    def test_report_each_maximum_separately(self):
        raw = {key: value.copy() for key, value in self.raw.items()}
        i = np.flatnonzero(self.data["index"][:, 0] == 3)[0]
        raw["delta"][36, i, 1, 0] += 1e-6
        raw["dot"][37, i, 1, 2] -= 1.5e-6
        raw["lateDelta"][32, i, 0, 0] += 1.25e-6
        raw["lateDot"][38, i, 0, 0] -= 1.75e-6
        _, errors, _ = audit(self.data, raw)
        np.testing.assert_allclose(errors, [1e-6, 1.5e-6, 1.25e-6, 1.75e-6], atol=1e-12)

    def test_reject_mutated_assignments_and_missing_fields(self):
        for key, stage in (
            ("labels", 34),
            ("marker", 24),
            ("weight", 35),
            ("read", 33),
            ("strength", 36),
            ("logits", 38),
        ):
            value = self.raw[key].copy()
            value[stage].flat[0] += np.nan if key == "logits" else 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(self.data, {**self.raw, key: value})
        for key in _STAGED:
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit(self.data, {**self.raw, key: self.raw[key][:39]})

    def test_reject_active_and_forbidden_changes(self):
        for key, stage, change in (
            ("delta", 26, 3e-6),
            ("dot", 39, 3e-6),
            ("delta", 27, 1e-12),
            ("dot", 33, 1e-12),
            ("lateDelta", 36, 1e-12),
            ("lateDot", 36, 1e-12),
            ("lateDot", 31, 3e-6),
            ("lateDelta", 19, 3e-6),
        ):
            value = self.raw[key].copy()
            value[stage].flat[0] += change
            with self.subTest(key=key, stage=stage), self.assertRaises(ValueError):
                audit(self.data, {**self.raw, key: value})
        inactive = np.argwhere(self.raw["labels"][23] == 0)[0]
        dot = self.raw["dot"].copy()
        dot[23, *inactive] = 1e-10
        with self.assertRaises(ValueError):
            audit(self.data, dict(self.raw, dot=dot))

    def test_uncentered_and_ungated_controls_are_distinct(self):
        for stage in (37, 38):
            value = self.raw["dot"].copy()
            value[stage] = value[19]
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                audit(self.data, dict(self.raw, dot=value))
