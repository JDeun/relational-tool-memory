"""Hand-specified route scorecards on synthetic paired cells."""

import unittest
from copy import deepcopy

import numpy as np
from rtm_repair_memodaydory_route_check import check


def fixture(overrides=None):
    conflict = np.tile([True, True, False, False], (8, 1))
    english = np.tile([True, False, True, False], (8, 1))
    yes = np.ones((8, 4, 2), bool)
    yes[..., 1] = ~conflict
    order = np.tile(np.arange(14, dtype=np.int64), (8, 1))
    counts = [[20, 20] for _ in range(14)]
    counts[0], counts[7], counts[8] = [16, 16], [0, 0], [22, 22]
    counts[9], counts[13] = [24, 8], [20, 22]
    for i, row in (overrides or {}).items():
        counts[i] = row
    # Each type has one slot per language. Fill the same prefix in each.
    right = np.zeros((14, 8, 4, 2), bool)
    for i, row in enumerate(counts):
        for t, n in enumerate(row):
            for j in range(n // 2):
                right[i, j // 2, 2 * t : 2 * t + 2, j % 2] = True
    hits = list(map(sum, counts))
    unit = [1000] * 14
    unit[1:4] = [1100] * 3
    unit[8] = 1155
    peaks = [100] * 14
    peaks[8] = 105
    raw = {
        "scores": (right == yes).astype(np.float32),
        "ns": np.outer(np.array(unit, np.int64) * 10**6, [3, 4, 5, 6, 7, 1, 2, 8]),
        "peak": np.repeat(np.array(peaks, np.int64)[:, None], 8, 1) * 2**20,
        "baseline": np.full((14, 8), 90 * 2**20, np.int64),
        "lengths": np.full((8, 8), 16, np.int64),
        "order": order.copy(),
    }
    card = {
        "hits": hits,
        "byType": counts,
        "language": [[h // 2, h // 2] for h in hits],
        "corrected": [
            [max(0, v - counts[0][t]) for t, v in enumerate(row)] for row in counts
        ],
        "harmed": [
            [max(0, counts[0][t] - v) for t, v in enumerate(row)] for row in counts
        ],
        "seconds": [36 * u / 1000 for u in unit],
        "perCorrect": [
            36 * u / (1000 * h) if h else None for u, h in zip(unit, hits, strict=True)
        ],
        "medianSeconds": [4.5 * u / 1000 for u in unit],
        "p95Seconds": [7.65 * u / 1000 for u in unit],
        "minSeconds": [u / 1000 for u in unit],
        "maxSeconds": [8 * u / 1000 for u in unit],
        "peakMiB": peaks,
        "extraMiB": [p - 90 for p in peaks],
        "bestDirect": 5,
        "improved": True,
        "moreCorrect": True,
        "betterThanPrior": True,
        "source": True,
        "cost": True,
        "superior": True,
    }
    return raw, (yes, conflict, english, order), card


class RouteCheck(unittest.TestCase):
    def test_exact_boundary_and_direct_tie(self):
        raw, inputs, card = fixture()
        self.assertEqual(
            check(raw, *inputs, {**card, "otherDiagnostics": []}),
            {**card, "reproduced": True},
        )
        # Ratios are exactly 21/20 before a single extra nanosecond or byte.
        for key in ("peak", "ns"):
            data, saved = deepcopy(raw), deepcopy(card)
            data[key][8, 0] += 1
            if key == "peak":
                saved["peakMiB"][8] += 1 / 2**20
                saved["extraMiB"][8] += 1 / 2**20
            else:
                saved["seconds"][8] += 1e-9
                saved["perCorrect"][8] += 1e-9 / 44
            saved["cost"] = saved["superior"] = False
            self.assertTrue(check(data, *inputs, saved)["reproduced"])

    def test_strict_comparisons_and_type_regression(self):
        for index, gate, counts in (
            (0, "moreCorrect", [22, 22]),
            (4, "betterThanPrior", [22, 22]),
            (6, "betterThanPrior", [22, 22]),
            (10, "source", [22, 22]),
            (11, "source", [22, 22]),
            (13, "improved", [22, 22]),
            (13, "improved", [24, 18]),
            (13, "improved", [18, 24]),
        ):
            raw, inputs, saved = fixture({index: counts})
            saved[gate] = saved["superior"] = False
            with self.subTest(index=index, counts=counts):
                self.assertTrue(check(raw, *inputs, saved)["reproduced"])
        raw, inputs, saved = fixture({12: [22, 22]})
        saved["bestDirect"] = 12
        saved["moreCorrect"] = saved["cost"] = saved["superior"] = False
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_zero_hits_and_paired_rss(self):
        raw, inputs, saved = fixture({8: [0, 0]})
        for k in (
            "improved",
            "moreCorrect",
            "betterThanPrior",
            "source",
            "cost",
            "superior",
        ):
            saved[k] = False
        raw["peak"][2, 1] -= 2**20
        raw["baseline"][2, 1] -= 3 * 2**20
        saved["extraMiB"][2] = 12
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])
        saved["perCorrect"][8] = 0
        with self.assertRaises(ValueError):
            check(raw, *inputs, saved)

    def test_language_partition_and_paired_damage(self):
        raw, inputs, saved = fixture()
        # Lose one English base hit, gain a Korean hit of the same type.
        raw["scores"][9, 0, 0, 0] = 0
        raw["scores"][9, 7, 1, 0] = 1
        saved["language"][9] = [15, 17]
        saved["corrected"][9] = [9, 0]
        saved["harmed"][9] = [1, 8]
        self.assertTrue(check(raw, *inputs, saved)["reproduced"])

    def test_tampered_capture_and_summary(self):
        raw, inputs, card = fixture()
        for name in card:
            with self.subTest(name=name), self.assertRaises(ValueError):
                check(raw, *inputs, {**card, name: "altered"})
        for key, value in (
            ("scores", np.nan),
            ("lengths", 0),
            ("ns", -1),
            ("peak", 1),
            ("order", 1),
        ):
            data = deepcopy(raw)
            data[key].flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(data, *inputs, card)
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: raw[key].astype(float)}, *inputs, card)
        with self.assertRaises(ValueError):
            check(raw, inputs[0], ~inputs[1], *inputs[2:], card)
        with self.assertRaises(ValueError):
            check(raw, *inputs, {**card, "cost": 1})
