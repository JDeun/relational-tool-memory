"""Synthetic scorecards for the eighteen independent replication paths."""

import unittest

import numpy as np
from rtm_repair_memodaydory_repeat_check import check

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17)


def fixture(winner=None):
    batch, q = np.indices((8, 4))
    numeric = q < 2
    conflict = q % 2 == 0
    language = batch < 4
    signal = conflict | (batch % 4 < 2)
    left = batch % 2 == 0
    yes = np.stack((left, left ^ conflict), axis=-1)
    s = np.full((18, 8, 4, 2), -1, np.float32)
    s[2] = [-0.4, -0.2]
    if winner in (16, 17):
        s[2] = np.where(yes, -0.2, -0.6)
        if winner == 17:
            s[2, ~signal] = np.where(yes[~signal], 0.2, -0.2)
    s[3] = [-0.8, -0.7]
    s[7] = np.where(yes, 1, -1)
    s[7, ~signal] *= -1
    s[8] = np.where(yes, 2, -2)
    s[8, conflict] *= -1
    for b, j in np.ndindex(8, 4):
        a = s[:, b, j]
        a[4:6] = a[2:4] + np.float32(0.8)
        a[16] = a[2] + np.float32(0.4)
        if signal[b, j]:
            a[9:11] = a[7:9]
            a[11:14] = a[[4, 3, 5]]
            a[17] = a[16]
        else:
            a[9:11] = a[[8, 7]]
            a[11:14] = a[17] = a[2]
        for idx in (2, 3):
            x, y = a[idx]
            mid = (x + y) * np.float32(0.5)
            a[idx + 12] = (x - mid, y - mid) if signal[b, j] else mid
    order = np.stack([np.roll(np.arange(18, dtype=np.int64), i) for i in range(8)])
    raw = {
        "scores": s,
        "signal": signal,
        "shared": numeric & ~signal,
        "numeric": numeric,
        "order": order.copy(),
    }
    for key in ("early", "h42", "vectors", "diag"):
        d = 6 if key == "diag" else 3072
        a = np.ones((4, 8, 8, d), np.float32)
        a[1] = 0 if key == "early" else -1
        for b, j in np.ndindex(8, 4):
            idx = slice(2 * j, 2 * j + 2)
            src = [0, 1] if signal[b, j] else [1, 0]
            a[2:, b, idx] = a[src, b, idx]
        raw[key] = a
    return raw, (yes, conflict, language, order)


def card(raw, args, *, fastest=(16, 17), **flags):
    yes, conflict, language, _ = args
    good = (raw["scores"] > 0) == yes
    hits = good.sum((1, 2, 3)).tolist()

    def split(valid, mask):
        return [[int(row[mask].sum()), int(row[~mask].sum())] for row in valid]

    # With twice as many hits, 2.1 times the duration is just within budget.
    scale = [10 if i in fastest else 11 for i in range(18)]
    scale[9] = 21
    raw["ns"] = np.outer(np.array(scale, np.int64) * 10**8, [4, 8, 2, 1, 7, 5, 6, 3])
    peaks = [100] * 18
    peaks[9] = 105
    raw["peak"] = np.tile(np.array(peaks, np.int64)[:, None] * 2**20, (1, 8))
    raw["baseline"] = np.full((18, 8), 80 * 2**20, np.int64)
    raw["peak"][:, 1] -= 2**20
    raw["baseline"][:, 1] -= 4 * 2**20
    gates = dict.fromkeys(
        ("cost", "moreCorrect", "improved", "source", "betterThanPrior"), True
    )
    gates.update(flags)
    return {
        "hits": hits,
        "byType": split(good, conflict),
        "language": split(good, language),
        "corrected": split(good & ~good[0], conflict),
        "harmed": split(~good & good[0], conflict),
        "seconds": [36 * t / 10 for t in scale],
        "perCorrect": [
            36 * t / (10 * n) if n else None for t, n in zip(scale, hits, strict=True)
        ],
        "medianSeconds": [4.5 * t / 10 for t in scale],
        "p95Seconds": [7.65 * t / 10 for t in scale],
        "minSeconds": [t / 10 for t in scale],
        "maxSeconds": [8 * t / 10 for t in scale],
        "peakMiB": peaks,
        "extraMiB": [p - 77 for p in peaks],
        "bestDirect": min(fastest),
        **gates,
        "superior": all(gates.values()),
    }


class RepeatCheck(unittest.TestCase):
    def test_fastest_direct_and_tie(self):
        raw, args = fixture()
        saved = card(raw, args)
        self.assertEqual(saved["hits"][7:11], [48, 32, 64, 16])
        self.assertEqual([saved["hits"][i] for i in DIRECT], [32] * 12)
        self.assertEqual(check(raw, *args, saved), {**saved, "reproduced": True})
        for j in DIRECT:
            with self.subTest(arm=j):
                self.assertTrue(
                    check(raw, *args, card(raw, args, fastest=(j,)))["superior"]
                )

    def test_perfect_offset_blocks_adoption_even_if_slower(self):
        for j in (16, 17):
            raw, args = fixture(j)
            saved = card(raw, args, fastest=(1,), moreCorrect=False, cost=False)
            saved["bestDirect"] = j
            with self.subTest(arm=j):
                self.assertEqual(saved["hits"][j], 64)
                self.assertFalse(check(raw, *args, saved)["superior"])

    def test_fp32_replay_checks_both_branches_and_signed_zero(self):
        raw, args = fixture()
        saved = card(raw, args)
        for arm in (4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17):
            for batch in (0, 2):
                bad = raw["scores"].copy()
                idx = (arm, batch, 1, 1)
                bad[idx] = np.nextafter(bad[idx], np.float32(-np.inf))
                with self.subTest(arm=arm, batch=batch), self.assertRaises(ValueError):
                    check({**raw, "scores": bad}, *args, saved)
        for arm in (16, 17):
            bad = raw["scores"].copy()
            bad[arm, 0, 0, 0] = -0.0
            with self.assertRaisesRegex(ValueError, f"path {arm}"):
                check({**raw, "scores": bad}, *args, saved)

    def test_cost_limits(self):
        raw, args = fixture()
        for key in ("peak", "ns"):
            saved = card(raw, args, cost=False)
            raw[key][9, 0] += 1
            if key == "peak":
                saved["peakMiB"][9] += 1 / 2**20
            else:
                saved["seconds"][9] += 1e-9
                saved["perCorrect"][9] += 1e-9 / 64
                saved["medianSeconds"][9] += 0.5e-9
            with self.subTest(key=key):
                self.assertFalse(check(raw, *args, saved)["superior"])

    def test_trace_and_partition_checks(self):
        raw, args = fixture()
        saved = card(raw, args)
        for key in ("early", "h42", "vectors", "diag"):
            for arm, batch in ((2, 0), (3, 2)):
                bad = raw[key].copy()
                bad[arm, batch, 3, -1] += 1
                with (
                    self.subTest(key=key, arm=arm),
                    self.assertRaisesRegex(ValueError, key),
                ):
                    check({**raw, key: bad}, *args, saved)
        for key in ("numeric", "signal", "shared"):
            bad = raw[key].copy()
            bad[0, 0] = ~bad[0, 0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *args, saved)
        bad = raw["numeric"].copy()
        bad[0, [0, 3]] = [False, True]
        with self.assertRaisesRegex(ValueError, "within question type"):
            check({**raw, "numeric": bad}, *args, saved)

    def test_bad_measurement_schedule_or_gate(self):
        raw, args = fixture()
        saved = card(raw, args)
        for key, values in raw.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: values[:-1]}, *args, saved)
        for key, value in (
            ("ns", 0),
            ("baseline", 10**10),
            ("scores", np.inf),
            ("order", 1),
        ):
            bad = raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *args, saved)
        for key in saved:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *args, {**saved, key: "invalid"})
