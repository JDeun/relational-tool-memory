"""Independent synthetic fixtures for 22-path unit conversion scoring."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_unit_check import check


def fixture(overrides=None):
    # Each type and language occurs in exactly one pair per batch.
    conflict = np.tile([True, False, True, False], (8, 1))
    english = np.tile([True, True, False, False], (8, 1))
    yes = np.stack((~english, ~english ^ conflict), axis=2)
    order = np.stack([np.roll(np.arange(22, dtype=np.int64), j) for j in range(8)])
    parts = [[20, 20] for _ in range(22)]
    parts[0], parts[5], parts[16] = [16, 16], [20, 22], [22, 22]
    # All three excluded controls outperform the highest-ranked direct path.
    parts[2], parts[13], parts[17] = [22, 20], [22, 20], [20, 22]
    for index, counts in (overrides or {}).items():
        parts[index] = counts
    hits = list(map(sum, parts))
    correct = np.zeros((22, 8, 4, 2), bool)
    for i, row in enumerate(parts):
        for t, n in enumerate(row):
            for pair in range(n // 2):
                correct[i, pair // 2, t::2, pair % 2] = True
    # Zero must be read as No.
    scores = (correct == yes).astype(np.float32)
    scale = [1100] * 22
    scale[16] = 1155
    scale[18:21] = [1001, 1000, 1000]
    times = np.outer(np.array(scale, np.int64) * 10**6, [1, 8, 3, 5, 7, 6, 4, 2])
    peaks = [100] * 22
    peaks[16] = 105
    rss = np.tile(np.array(peaks, np.int64)[:, None], (1, 8)) * 2**20
    baseline = np.full_like(rss, 90 * 2**20)
    # The largest increment occurs away from the largest absolute peak.
    rss[:, 1] -= 2**20
    baseline[:, 1] -= 4 * 2**20
    raw = {
        "scores": scores,
        "order": order.copy(),
        "ns": times,
        "peak": rss,
        "baseline": baseline,
        "lengths": np.full((2, 8, 8), 19, np.int64),
        "isolatedLengths": np.full((2, 8, 8), 12, np.int64),
    }
    saved = {
        "hits": hits,
        "byType": parts,
        "language": [[n // 2, n // 2] for n in hits],
        "corrected": [[max(x - 16, 0) for x in part] for part in parts],
        "harmed": [[max(16 - x, 0) for x in part] for part in parts],
        "seconds": [36 * s / 1000 for s in scale],
        "perCorrect": [
            36 * s / (1000 * n) if n else None for s, n in zip(scale, hits, strict=True)
        ],
        "medianSeconds": [4.5 * s / 1000 for s in scale],
        "p95Seconds": [7.65 * s / 1000 for s in scale],
        "minSeconds": [s / 1000 for s in scale],
        "maxSeconds": [8 * s / 1000 for s in scale],
        "peakMiB": peaks,
        "extraMiB": [p - 87 for p in peaks],
        "bestDirect": 19,
        "cost": True,
        "improved": True,
        "moreCorrect": True,
        "betterThanPrior": True,
        "source": True,
        "superior": True,
    }
    return raw, (yes, conflict, english, order), saved


class UnitCheck(unittest.TestCase):
    def test_hybrid_exclusion_tie_break_and_exact_boundary(self):
        raw, inputs, saved = fixture()
        verified = check(raw, *inputs, {**saved, "extra": 3})
        self.assertEqual(
            json.loads(json.dumps(verified)), {**saved, "reproduced": True}
        )
        for key in ("peak", "ns"):
            raw, inputs, saved = fixture()
            raw[key][16, 2] += 1
            if key == "peak":
                saved["peakMiB"][16] += 1 / 2**20
            else:
                saved["seconds"][16] += 1e-9
                saved["perCorrect"][16] += 1e-9 / 44
            saved["cost"] = saved["superior"] = False
            self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_every_direct_path_can_win(self):
        for arm in (1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21):
            raw, inputs, saved = fixture({arm: [22, 22]})
            saved["bestDirect"] = arm
            saved["moreCorrect"] = saved["superior"] = False
            saved["cost"] = arm not in (18, 19, 20)
            with self.subTest(arm=arm):
                self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_strict_source_prior_and_type_checks(self):
        raw, inputs, saved = fixture({0: [22, 22]})
        saved["corrected"] = [[0, 0] for _ in range(22)]
        saved["harmed"] = [[22 - x for x in row] for row in saved["byType"]]
        saved["moreCorrect"] = saved["superior"] = False
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])
        for arm in (2, 3, 4, 6, 13, 14, 15, 17):
            raw, inputs, saved = fixture({arm: [22, 22]})
            saved["betterThanPrior" if arm in (2, 3, 4, 6) else "source"] = False
            saved["superior"] = False
            with self.subTest(arm=arm):
                self.assertTrue(check(raw, *inputs, saved)["reproduced"])
        for counts in ([22, 22], [24, 18], [18, 24]):
            raw, inputs, saved = fixture({5: counts})
            saved["improved"] = saved["superior"] = False
            self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_no_correct_answers(self):
        raw, inputs, saved = fixture({16: [0, 0]})
        for key in (
            "moreCorrect",
            "betterThanPrior",
            "source",
            "cost",
            "improved",
            "superior",
        ):
            saved[key] = False
        result = check(raw, *inputs, saved)
        self.assertIsNone(result["perCorrect"][16])

    def test_reject_changed_scores_fields_and_order(self):
        raw, inputs, saved = fixture()
        for key in saved:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *inputs, {**saved, key: "invalid"})
        for key, value in (
            ("scores", np.nan),
            ("order", 19),
            ("ns", 0),
            ("baseline", 10**10),
            ("lengths", 0),
        ):
            bad = raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *inputs, saved)
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: raw[key][:-1]}, *inputs, saved)

    def test_require_shorter_isolated_lengths_for_every_question(self):
        raw, inputs, saved = fixture()
        for key in ("lengths", "isolatedLengths"):
            for bad in (None, raw[key].astype(np.int32), raw[key].astype(float)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check({**raw, key: bad}, *inputs, saved)
        for condition in (0, 1):
            for value in (-1, 0, 19, 20):
                raw["isolatedLengths"][condition, 7, 4] = value
                with (
                    self.subTest(condition=condition, value=value),
                    self.assertRaises(ValueError),
                ):
                    check(raw, *inputs, saved)
            raw["isolatedLengths"][condition, 7, 4] = 18
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_conversion_can_shrink_or_enlarge_either_prompt(self):
        raw, inputs, saved = fixture()
        # Condition 1 is shorter, longer, or unchanged on different rows.
        # Comparing isolated lengths to the other condition would fail.
        raw["lengths"][1, 0, :4] = [9, 31, 15, 25]
        raw["isolatedLengths"][1, 0, :4] = [8, 23, 14, 10]
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_one_extra_hit_is_insufficient(self):
        raw, inputs, saved = fixture()
        # An English conflict response now succeeds for arm 5, leaving 43 vs 44.
        raw["scores"][5, 5, 0, 0] = 0
        saved["hits"][5] = 43
        saved["language"][5][0] += 1
        saved["byType"][5][0] += 1
        saved["corrected"][5][0] += 1
        saved["perCorrect"][5] = saved["seconds"][5] / 43
        saved["improved"] = saved["superior"] = False
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_zero_direct_accuracy_fails_cost(self):
        direct = (1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21)
        raw, inputs, saved = fixture({i: [0, 0] for i in direct})
        saved["cost"] = saved["superior"] = False
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])
