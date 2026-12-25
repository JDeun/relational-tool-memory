"""Hand-built switching, trace and cost examples for the 16-path audit."""

import unittest

import numpy as np
from rtm_repair_memodaydory_toggle_check import check

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15)


def switched(raw):
    s = raw["scores"]
    for b, j in np.ndindex(8, 4):
        row = s[:, b, j]
        row[4:6] = row[2:4] + np.float32(0.8)
        if raw["signal"][b, j]:
            row[9:11] = row[7:9]
            row[11:14] = row[[4, 3, 5]]
        else:
            row[9:11] = row[[8, 7]]
            row[11:14] = row[2]
        for arm in (2, 3):
            a, z = row[arm]
            mean = (a + z) * np.float32(0.5)
            row[arm + 12] = (a - mean, z - mean) if raw["signal"][b, j] else mean


def fixture():
    conflict = np.tile([True, False, True, False], (8, 1))
    numeric = np.tile([True, True, False, False], (8, 1))
    english = np.broadcast_to(np.arange(8)[:, None] < 4, (8, 4)).copy()
    left = np.broadcast_to(np.arange(8)[:, None] % 2 == 0, (8, 4))
    yes = np.stack((left, left ^ conflict), axis=-1)
    signal = conflict.copy()
    signal[::2, 1] = True
    signal[1::2, 3] = True
    order = np.stack([np.roll(np.arange(16, dtype=np.int64), i) for i in range(8)])
    s = np.full((16, 8, 4, 2), -1, np.float32)
    s[2] = [-0.8, -0.7]
    s[3] = [-0.25, -1.75]
    right = np.where(yes, 1, -1)
    s[7] = right
    s[7, ~signal] *= -1
    s[8] = 2 * right
    s[8, conflict] *= -1
    raw = {
        "scores": s,
        "shared": numeric & ~signal,
        "numeric": numeric,
        "signal": signal,
        "order": order.copy(),
    }
    switched(raw)
    for name in ("early", "h42", "vectors", "diag"):
        d = 6 if name == "diag" else 3072
        rows = np.arange(1, 8 * 8 * d + 1, dtype=np.float32).reshape(8, 8, d)
        trace = np.empty((4, 8, 8, d), np.float32)
        trace[0] = rows
        trace[1] = 0 if name == "early" else -rows
        for b, j in np.ndindex(8, 4):
            rowslice = slice(2 * j, 2 * j + 2)
            for dest in (2, 3):
                src = (dest - 2) ^ int(not signal[b, j])
                trace[dest, b, rowslice] = trace[src, b, rowslice]
        raw[name] = trace
    return raw, (yes, conflict, english, order)


def card(raw, args, *, fastest=(5, 15), **gates):
    yes, conflict, english, _ = args
    good = (raw["scores"] > 0) == yes

    def counts(valid, mask):
        return [[int(row[mask].sum()), int(row[~mask].sum())] for row in valid]

    hits = good.sum((1, 2, 3)).tolist()
    # All direct arms tie on 32. Candidate has 64, so this puts both costs at 105%.
    scales = [1000 if j in fastest else 1100 for j in range(16)]
    scales[9] = 2100
    raw["ns"] = np.outer(
        np.array(scales, np.int64) * 10**6, [3, 10, 8, 17, 14, 20, 1, 7]
    )
    peaks = [100] * 16
    peaks[9] = 105
    raw["peak"] = np.tile(np.array(peaks, np.int64)[:, None], (1, 8)) * 2**20
    raw["baseline"] = np.full((16, 8), 90 * 2**20, np.int64)
    raw["peak"][:, 1] -= 2**20
    raw["baseline"][:, 1] -= 4 * 2**20
    flags = dict.fromkeys(
        ("cost", "improved", "moreCorrect", "betterThanPrior", "source"), True
    )
    flags.update(gates)
    return {
        "hits": hits,
        "byType": counts(good, conflict),
        "language": counts(good, english),
        "corrected": counts(good & ~good[0], conflict),
        "harmed": counts(~good & good[0], conflict),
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
        "bestDirect": min(fastest),
        **flags,
        "superior": all(flags.values()),
    }


class ToggleCheck(unittest.TestCase):
    def setUp(self):
        self.raw, self.args = fixture()
        self.saved = card(self.raw, self.args)

    def test_switches_and_tied_direct_cost(self):
        self.assertEqual(self.saved["hits"][7:11], [48, 32, 64, 16])
        self.assertEqual([self.saved["hits"][j] for j in DIRECT], [32] * 10)
        actual = check(self.raw, *self.args, {**self.saved, "diagnostic": 0})
        self.assertEqual(actual, {**self.saved, "reproduced": True})
        for arm in DIRECT:
            saved = card(self.raw, self.args, fastest=(arm,))
            with self.subTest(arm=arm):
                self.assertTrue(check(self.raw, *self.args, saved)["superior"])

    def test_one_more_byte_or_nanosecond(self):
        for key in ("peak", "ns"):
            saved = card(self.raw, self.args, cost=False)
            self.raw[key][9, 0] += 1
            if key == "peak":
                saved["peakMiB"][9] += 1 / 2**20
            else:
                saved["seconds"][9] += 1e-9
                saved["perCorrect"][9] += 1e-9 / 64
            with self.subTest(key=key):
                self.assertFalse(check(self.raw, *self.args, saved)["superior"])

    def test_two_extra_hits_and_strict_controls(self):
        s = self.raw["scores"]
        s[7] = s[9]
        b, j = np.argwhere(~self.raw["signal"])[0]
        for wrong in (1, 2):
            s[7, b, j, :wrong] = -s[9, b, j, :wrong]
            switched(self.raw)
            saved = card(self.raw, self.args, improved=wrong == 2)
            self.assertEqual(check(self.raw, *self.args, saved)["improved"], wrong == 2)
        for arm in (0, 1, 6, 8):
            raw, args = fixture()
            raw["scores"][arm] = raw["scores"][9]
            switched(raw)
            saved = card(
                raw,
                args,
                moreCorrect=arm not in (0, 1),
                betterThanPrior=arm not in (6, 8),
                cost=arm != 1,
            )
            if arm == 1:
                saved["bestDirect"] = 1
            with self.subTest(arm=arm):
                self.assertFalse(check(raw, *args, saved)["superior"])
        s[7] = s[8] = s[9]
        switched(self.raw)
        saved = card(
            self.raw, self.args, improved=False, betterThanPrior=False, source=False
        )
        self.assertFalse(check(self.raw, *self.args, saved)["source"])

    def test_one_ulp_change_in_conditional_or_direct_scores(self):
        for j in (4, 5, 9, 10, 11, 12, 13, 14, 15):
            for b, k in ((0, 0), (0, 3)):
                bad = self.raw["scores"].copy()
                bad[j, b, k, 0] = np.nextafter(bad[j, b, k, 0], np.float32(-np.inf))
                with (
                    self.subTest(arm=j, signal=self.raw["signal"][b, k]),
                    self.assertRaises(ValueError),
                ):
                    check({**self.raw, "scores": bad}, *self.args, self.saved)

    def test_both_sides_of_every_trace(self):
        for name in ("h42", "vectors", "diag", "early"):
            bad = self.raw[name].copy()
            for which, row in ((2, 0), (2, 7), (3, 1), (3, 6)):
                bad[which, 0, row, -1] += 1
                with (
                    self.subTest(name=name, which=which, row=row),
                    self.assertRaisesRegex(ValueError, name),
                ):
                    check({**self.raw, name: bad}, *self.args, self.saved)
                bad[which, 0, row, -1] -= 1

    def test_mask_counts_and_conflicts(self):
        for key in ("numeric", "shared", "signal"):
            bad = self.raw[key].copy()
            bad[0, 0] = ~bad[0, 0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**self.raw, key: bad}, *self.args, self.saved)
        # Swap a signal conflict and a signal invariant between the two types.
        # Totals, shared membership and agreement with all answers remain valid.
        bad = self.raw["numeric"].copy()
        bad[1, [0, 3]] = [False, True]
        with self.assertRaisesRegex(ValueError, "within question type"):
            check({**self.raw, "numeric": bad}, *self.args, self.saved)

    def test_reject_invalid_measurements_and_changed_fields(self):
        for key, array in self.raw.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**self.raw, key: array[:-1]}, *self.args, self.saved)
        for key, value in (
            ("ns", 0),
            ("baseline", 10**10),
            ("scores", np.nan),
            ("order", 1),
        ):
            bad = self.raw[key].copy()
            bad.flat[0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**self.raw, key: bad}, *self.args, self.saved)
        for key in self.saved:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(self.raw, *self.args, {**self.saved, key: "invalid"})
