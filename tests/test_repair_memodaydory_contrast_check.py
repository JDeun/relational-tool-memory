"""Synthetic paired contrasts, selection ties and exact cost boundaries."""

import unittest

import numpy as np
from rtm_repair_memodaydory_contrast_check import check


def fixture(overrides=None):
    conflict = np.tile([True, True, False, False], (8, 1))
    english = np.tile([True, False, True, False], (8, 1))
    yes = np.ones((8, 4, 2), bool)
    yes[..., 1] = ~conflict
    order = np.tile(np.arange(16, dtype=np.int64), (8, 1))
    counts = [[20, 20] for _ in range(16)]
    counts[0], counts[7], counts[8] = [16, 16], [20, 22], [22, 22]
    # The exploratory arm has perfect accuracy and must not displace arm 8.
    counts[9] = [32, 32]
    for i, row in (overrides or {}).items():
        counts[i] = row
    hits = list(map(sum, counts))
    right = np.zeros((16, 8, 4, 2), bool)
    # All paths answer a prefix per type, alternating English and Korean.
    prefix = np.arange(32).reshape(8, 2, 2).transpose(0, 2, 1)
    for i, row in enumerate(counts):
        for t, n in enumerate(row):
            right[i, :, 2 * t : 2 * t + 2] = prefix < n
    unit = [1100] * 14 + [1000, 1000]
    unit[8] = 1155
    peaks = [100] * 16
    peaks[8] = 105
    raw = {
        "scores": (right == yes).astype(np.float32),
        "order": order.copy(),
        "lengths": np.full((8, 8), 10, np.int64),
        "ns": np.outer(np.array(unit, np.int64) * 10**6, [2, 5, 4, 3, 8, 6, 7, 1]),
        "baseline": np.full((16, 8), 90 * 2**20, np.int64),
        "peak": np.repeat(np.array(peaks, np.int64)[:, None], 8, 1) * 2**20,
    }
    card = {
        "hits": hits,
        "byType": counts,
        "language": [[(a + 1) // 2 + (b + 1) // 2, a // 2 + b // 2] for a, b in counts],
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
        "extraMiB": [v - 90 for v in peaks],
        "bestDirect": 14,
        "improved": True,
        "moreCorrect": True,
        "betterThanPrior": True,
        "source": True,
        "cost": True,
        "superior": True,
    }
    return raw, (yes, conflict, english, order), card


class ContrastCheck(unittest.TestCase):
    def test_exact_boundaries_and_exploratory_arm(self):
        raw, inputs, card = fixture()
        self.assertEqual(
            check(raw, *inputs, {**card, "diag": []}), {**card, "reproduced": True}
        )
        # Both cost ratios start at exactly 21/20.
        for key in ("ns", "peak"):
            raw, inputs, card = fixture()
            raw[key][8, 0] += 1
            if key == "ns":
                card["seconds"][8] += 1e-9
                card["perCorrect"][8] += 1e-9 / 44
            else:
                card["peakMiB"][8] += 1 / 2**20
                card["extraMiB"][8] += 1 / 2**20
            card["cost"] = card["superior"] = False
            self.assertTrue(check(raw, *inputs, card)["reproduced"])

    def test_every_direct_path_can_win(self):
        for j in (1, 2, 3, 5, 12, 13, 14, 15):
            raw, inputs, card = fixture({j: [22, 22]})
            card["bestDirect"] = j
            card["moreCorrect"] = card["superior"] = False
            # For equal hits, 1155 / 1100 passes whereas 1155 / 1000 fails.
            card["cost"] = j < 14
            with self.subTest(direct=j):
                self.assertTrue(check(raw, *inputs, card)["reproduced"])

    def test_strict_secondary_gates_and_type_regressions(self):
        for j, counts, gate in (
            (0, [22, 22], "moreCorrect"),
            (4, [22, 22], "betterThanPrior"),
            (6, [22, 22], "betterThanPrior"),
            (7, [21, 22], "improved"),
            (7, [23, 19], "improved"),
            (7, [19, 23], "improved"),
            (10, [22, 22], "source"),
            (11, [22, 22], "source"),
        ):
            raw, inputs, card = fixture({j: counts})
            card[gate] = card["superior"] = False
            with self.subTest(j=j, counts=counts):
                self.assertTrue(check(raw, *inputs, card)["reproduced"])

    def test_no_hits_and_paired_memory(self):
        raw, inputs, card = fixture({8: [0, 0]})
        for key in (
            "improved",
            "moreCorrect",
            "betterThanPrior",
            "source",
            "cost",
            "superior",
        ):
            card[key] = False
        raw["peak"][15, 2] -= 2**20
        raw["baseline"][15, 2] -= 4 * 2**20
        card["extraMiB"][15] = 13
        self.assertTrue(check(raw, *inputs, card)["reproduced"])
        card["perCorrect"][8] = 0
        with self.assertRaises(ValueError):
            check(raw, *inputs, card)

    def test_tampering_and_short_capture(self):
        raw, inputs, card = fixture()
        for key in card:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *inputs, {**card, key: "altered"})
        for key, value in (
            ("ns", 0),
            ("peak", 1),
            ("lengths", -1),
            ("scores", np.inf),
            ("order", 1),
        ):
            bad = raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *inputs, card)
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: raw[key][:-1]}, *inputs, card)
        with self.assertRaises(ValueError):
            check(raw, inputs[0], ~inputs[1], *inputs[2:], card)
        with self.assertRaises(ValueError):
            check(raw, *inputs, {**card, "cost": 1})
