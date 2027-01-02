"""Synthetic outcomes and measurement boundaries for the 32-path brief formula audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_brief_check import check

DIRECT = (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31)
SHIFTED = {28: 2, 29: 7, 30: 15, 31: 20}


def fixture(overrides=None):
    conflict = np.tile([True, True, False, False], (8, 1))
    english = np.tile([True, False, True, False], (8, 1))
    yes = np.stack((english, english ^ conflict), axis=-1)
    order = np.stack([np.roll(np.arange(32, dtype=np.int64), i) for i in range(8)])
    parts = [[20, 20] for _ in range(32)]
    parts[0], parts[8], parts[21] = [14, 18], [22, 20], [24, 20]
    parts[3], parts[24] = [20, 22], [22, 20]
    for arm, pair in (overrides or {}).items():
        parts[arm] = pair
        if arm in SHIFTED:
            parts[SHIFTED[arm]] = pair
    for shifted, original in SHIFTED.items():
        parts[shifted] = parts[original].copy()
    hits = list(map(sum, parts))
    # Each type fills its 16 English answers first, then the other language.
    correct = np.zeros((32, 8, 4, 2), dtype=bool)
    for arm, row in enumerate(parts):
        for t, count in enumerate(row):
            for k in range(count):
                correct[arm, k % 16 // 2, 2 * t + k // 16, k % 2] = True
    scales = [1100] * 32
    scales[12] = scales[26] = 1000
    scales[21] = 1155
    # For a single requested shifted winner, break the accuracy tie on time.
    if len(overrides or {}) == 1 and next(iter(overrides)) in SHIFTED:
        scales[SHIFTED[next(iter(overrides))]] = 1101
    times = np.outer(np.array(scales, np.int64) * 10**6, [3, 10, 8, 17, 14, 20, 1, 7])
    peaks = [100] * 32
    peaks[21] = 105
    rss = np.tile(np.array(peaks, np.int64)[:, None], (1, 8)) * 2**20
    baseline = np.full_like(rss, 90 * 2**20)
    # The largest increase occurs in a different batch from the highest RSS.
    rss[:, 2] -= 2**20
    baseline[:, 2] -= 4 * 2**20
    raw = {
        "scores": np.where(correct == yes, 1.0, -2.0).astype(np.float32),
        "order": order.copy(),
        "shared": np.tile([True, False, False, False], (8, 1)),
        "numeric": np.tile([True, False, False, True], (8, 1)),
        "lengths": np.full((2, 8, 8), 17, np.int64),
        "isolatedLengths": np.full((2, 8, 8), 11, np.int64),
        "ns": times,
        "peak": rss,
        "baseline": baseline,
    }
    for shifted, original in SHIFTED.items():
        raw["scores"][shifted] = raw["scores"][original] + np.float32(0.8)
    # Distinct lengths in the two conditions and on either side of a pair.
    raw["isolatedLengths"][0] = 15
    raw["isolatedLengths"][1] += np.arange(8) % 3
    raw["formulaLengths"] = raw["isolatedLengths"][1] + [1, 7, 0, 0, 0, 0, 8, 2]
    raw["briefLengths"] = raw["isolatedLengths"][1] + [-1, 4, 0, 0, 0, 0, 0, 1]
    saved = {
        "hits": hits,
        "byType": parts,
        "language": [
            [sum(min(x, 16) for x in row), sum(max(x - 16, 0) for x in row)]
            for row in parts
        ],
        "corrected": [
            [max(x - y, 0) for x, y in zip(row, parts[0], strict=True)] for row in parts
        ],
        "harmed": [
            [max(y - x, 0) for x, y in zip(row, parts[0], strict=True)] for row in parts
        ],
        "seconds": [80 * s / 1000 for s in scales],
        "perCorrect": [
            80 * s / (1000 * n) if n else None
            for s, n in zip(scales, hits, strict=True)
        ],
        "medianSeconds": [9 * s / 1000 for s in scales],
        "p95Seconds": [18.95 * s / 1000 for s in scales],
        "minSeconds": [s / 1000 for s in scales],
        "maxSeconds": [20 * s / 1000 for s in scales],
        "peakMiB": peaks,
        "extraMiB": [p - 87 for p in peaks],
        "bestDirect": 12,
        "improved": True,
        "moreCorrect": True,
        "betterThanPrior": True,
        "source": True,
        "cost": True,
        "superior": True,
    }
    return raw, (yes, conflict, english, order), saved


class BriefCheck(unittest.TestCase):
    def test_equal_cost_and_tie_break(self):
        raw, args, saved = fixture()
        result = check(raw, *args, {**saved, "diagnostic": 1})
        self.assertEqual(result, {**saved, "reproduced": True})
        for key in ("ns", "peak"):
            raw, args, saved = fixture()
            raw[key][21, 0] += 1
            if key == "ns":
                saved["seconds"][21] += 1e-9
                saved["perCorrect"][21] += 1e-9 / 44
            else:
                saved["peakMiB"][21] += 1 / 2**20
            saved["cost"] = saved["superior"] = False
            with self.subTest(key=key):
                self.assertTrue(check(raw, *args, saved)["reproduced"])

    def test_every_direct_control_and_baseline(self):
        for arm in (0, *DIRECT):
            raw, args, saved = fixture({arm: [24, 20]})
            if arm:
                saved["bestDirect"] = arm
                saved["cost"] = arm not in (12, 26)
            saved["moreCorrect"] = saved["superior"] = False
            with self.subTest(arm=arm):
                self.assertTrue(check(raw, *args, saved)["reproduced"])

    def test_distinct_controls_and_two_hit_requirement(self):
        for key, controls in (
            ("betterThanPrior", (3, 4, 9, 10, 11)),
            ("source", (16, 17, 22, 23, 24)),
        ):
            for arm in controls:
                raw, args, saved = fixture({arm: [24, 20]})
                saved[key] = saved["superior"] = False
                with self.subTest(arm=arm):
                    self.assertTrue(check(raw, *args, saved)["reproduced"])
        for before in ([23, 20], [25, 17], [21, 21]):
            raw, args, saved = fixture({8: before})
            saved["improved"] = saved["superior"] = False
            with self.subTest(before=before):
                self.assertTrue(check(raw, *args, saved)["reproduced"])

    def test_zero_correct_disables_cost(self):
        raw, args, saved = fixture({arm: [0, 0] for arm in DIRECT})
        saved["cost"] = saved["superior"] = False
        self.assertIsNone(check(raw, *args, saved)["perCorrect"][12])
        raw, args, saved = fixture({21: [0, 0]})
        for key in (
            "cost",
            "improved",
            "moreCorrect",
            "betterThanPrior",
            "source",
            "superior",
        ):
            saved[key] = False
        self.assertIsNone(check(raw, *args, saved)["perCorrect"][21])

    def test_shared_numeric_counts_types_and_containment(self):
        raw, args, saved = fixture()
        for key in ("shared", "numeric"):
            for bad in (~raw[key], raw[key].astype(np.int8), raw[key].copy()):
                if np.array_equal(bad, raw[key]) and bad.dtype == np.bool_:
                    bad[7, 0] = False
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check({**raw, key: bad}, *args, saved)
        raw["shared"][5, :2] = [False, True]
        with self.assertRaises(ValueError):
            check(raw, *args, saved)

    def test_formula_lengths_on_both_members_of_numeric_pairs(self):
        raw, args, saved = fixture()
        original = raw["isolatedLengths"][1]
        for i in range(8):
            for diff in (-1, 0) if i in (0, 1, 6, 7) else (-1, 1):
                bad = raw["formulaLengths"].copy()
                bad[7, i] = original[7, i] + diff
                with self.subTest(row=i, diff=diff), self.assertRaises(ValueError):
                    check({**raw, "formulaLengths": bad}, *args, saved)
        for bad in (
            None,
            raw["formulaLengths"].astype(float),
            raw["formulaLengths"].astype(np.int32),
        ):
            with self.assertRaises(ValueError):
                check({**raw, "formulaLengths": bad}, *args, saved)

    def test_brief_lengths_need_only_shorten_the_full_formula(self):
        raw, args, saved = fixture()
        original = raw["isolatedLengths"][1]
        # Shorter, equal, longer than the unaugmented isolated prompt.
        for diff in (-2, 0, 4):
            raw["briefLengths"][5, 1] = original[5, 1] + diff
            self.assertTrue(check(raw, *args, saved)["reproduced"])
        for i in range(8):
            full = raw["formulaLengths"][3, i]
            for value in (
                (0, full, full + 1) if i in (0, 1, 6, 7) else (full - 1, full + 1)
            ):
                bad = raw["briefLengths"].copy()
                bad[3, i] = value
                with self.subTest(row=i, value=value), self.assertRaises(ValueError):
                    check({**raw, "briefLengths": bad}, *args, saved)
        for bad in (
            None,
            raw["briefLengths"].astype(np.int32),
            raw["briefLengths"].astype(float),
        ):
            with self.assertRaises(ValueError):
                check({**raw, "briefLengths": bad}, *args, saved)

    def test_offset_addition_is_exact_and_source_specific(self):
        raw, args, saved = fixture()
        scores = raw["scores"]
        for target, origin in SHIFTED.items():
            # The correct answer at this cell is No. A Python float addition
            # followed by conversion to float32 produces a tiny nonzero value.
            scores[origin, 0, 0, 1] = np.float32(-0.8)
            scores[target, 0, 0, 1] = np.float32(0)
            scores[origin, 0, 0, 0] = np.float32(origin)
            scores[target, 0, 0, 0] = np.float32(origin) + np.float32(0.8)
        self.assertTrue(check(raw, *args, saved)["reproduced"])
        for target, origin in SHIFTED.items():
            altered = scores[target].copy()
            altered[0, 0] = np.nextafter(altered[0, 0], np.float32(-np.inf))
            for wrong in (
                altered,
                scores[origin] + np.float32(0.79),
                (scores[origin].astype(float) + 0.8).astype(np.float32),
                scores[28 + (target + 1) % 4],
            ):
                bad = scores.copy()
                bad[target] = wrong
                with (
                    self.subTest(target=target),
                    self.assertRaisesRegex(ValueError, "offset"),
                ):
                    check({**raw, "scores": bad}, *args, saved)

    def test_offset_can_change_a_decision(self):
        raw, args, saved = fixture()
        # An originally correct English conflict cell becomes wrong for path 2
        # but adding 0.8 still recovers the original answer for path 28.
        raw["scores"][2, 0, 0, 0] = -0.5
        raw["scores"][28, 0, 0, 0] = np.float32(0.3)
        saved["hits"][2] -= 1
        saved["byType"][2][0] -= 1
        saved["language"][2][0] -= 1
        saved["harmed"][2][0] += 1
        saved["perCorrect"][2] = saved["seconds"][2] / saved["hits"][2]
        self.assertTrue(check(raw, *args, saved)["reproduced"])

    def test_pair_positions_can_change_across_batches(self):
        raw, args, saved = fixture()
        for i in range(8):
            for key in ("numeric", "shared"):
                raw[key][i] = np.roll(raw[key][i], i)
            raw["formulaLengths"][i] = raw["isolatedLengths"][1, i] + np.roll(
                [1, 7, 0, 0, 0, 0, 8, 2], 2 * i
            )
            raw["briefLengths"][i] = raw["isolatedLengths"][1, i] + np.roll(
                [-1, 4, 0, 0, 0, 0, 0, 1], 2 * i
            )
        self.assertTrue(check(raw, *args, saved)["reproduced"])

    def test_reject_malformed_measurements_and_modified_fields(self):
        raw, args, saved = fixture()
        for key in saved:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *args, {**saved, key: "corrupt"})
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: raw[key][:-1]}, *args, saved)
        for key, value in (
            ("scores", np.nan),
            ("order", 1),
            ("ns", 0),
            ("peak", 1),
            ("baseline", -1),
            ("isolatedLengths", 17),
            ("lengths", 0),
        ):
            bad = raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *args, saved)
        raw["order"][:, 0] = raw["order"][:, 1]
        with self.assertRaises(ValueError):
            check(raw, *args[:3], raw["order"], saved)
