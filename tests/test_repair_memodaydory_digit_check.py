"""Synthetic layer-42 contractions and final-score averaging controls."""

import unittest

import numpy as np
from rtm_repair_memodaydory_digit_check import check
from test_repair_memodaydory_divide_check import fixture as previous


def fixture():
    raw, (yes, conflict, english, _), frozen = previous()
    order = np.stack([np.roll(np.arange(33, dtype=np.int64), i) for i in range(8)])
    raw["order"] = order.copy()
    signal, numeric = raw["signal"], raw["numeric"]
    near = raw["near"] = numeric & signal & ~conflict
    boundary = raw["boundary"] = numeric & conflict & english
    grouped = raw["shared"] | near
    s = raw["scores"] = np.pad(raw["scores"], ((0, 6), (0, 0), (0, 0), (0, 0)))
    s[8] = np.where(yes, 2, -2)
    s[8, 0, 1] = [-2, 2]
    s[9] = np.where(signal[..., None], s[7], s[8])
    s[10] = np.where(signal[..., None], s[8], s[7])
    s[18] = np.where(numeric[..., None], s[8], s[9])
    s[19:22] = s[8]
    s[27] = s[8]
    s[27, 0, 1] = [2, 2]
    s[28] = s[27]
    s[28, 0, 0, 0] *= -1
    for k, src in enumerate((2, 24, 26, 8), 29):
        s[k] = s[src]
        for b, j in zip(*np.nonzero(grouped), strict=True):
            x, y = s[src, b, j]
            s[k, b, j] = (x + y) * np.float32(0.5)

    # Each pair has states +e0 and -e0. Its half-difference has length 1,
    # the cap is .05, and a probe separation log(3) gives a gate of .5.
    early = raw["early"]
    raw["early"] = np.concatenate((early, np.zeros_like(early[:3])))
    states = raw["h42"] = np.zeros_like(raw["early"])
    states[:, :, ::2, 0] = 1
    states[:, :, 1::2, 0] = -1
    vectors = raw["vectors"] = np.zeros_like(states)
    diag = raw["diag"] = np.zeros((11, 8, 8, 6), np.float32)
    for i in range(11):
        mask = {8: grouped, 9: grouped | boundary}.get(i, raw["shared"])
        gate = np.where(mask.repeat(2, axis=1), -1, 0.5).astype(np.float32)
        diag[i, :, ::2, 0] = np.log(3)
        diag[i, ..., 1] = gate
        diag[i, ..., 2] = 0.05
        diag[i, ..., 3] = 1
        diag[i, ..., 4] = abs(gate) * 0.05
        diag[i, ..., 5] = abs(gate)
        vectors[i, ..., 0] = states[i, ..., 0] * gate * 0.05
    return raw, (yes, conflict, english, order), frozen


def card(raw, args, fastest=29, **flags):
    yes, conflict, english, _ = args
    correct = (raw["scores"] > 0) == yes
    hits = correct.sum((1, 2, 3)).tolist()

    def parts(rows, mask):
        return [[int(x[mask].sum()), int(x[~mask].sum())] for x in rows]

    # Candidate with 64 hits vs a 32-hit control, exactly on both cost limits.
    scale = [11] * 33
    scale[fastest], scale[27] = 10, 21
    raw["ns"] = np.outer(np.array(scale, np.int64) * 10**8, [4, 8, 2, 1, 7, 5, 6, 3])
    peaks = [100] * 33
    peaks[27] = 105
    raw["peak"] = np.tile(np.array(peaks, np.int64)[:, None] * 2**20, (1, 8))
    raw["baseline"] = np.full((33, 8), 80 * 2**20, np.int64)
    gates = dict.fromkeys(
        ("cost", "improved", "source", "moreCorrect", "betterThanPrior"), True
    )
    gates.update(flags)
    return {
        "hits": hits,
        "byType": parts(correct, conflict),
        "language": parts(correct, english),
        "corrected": parts(correct & ~correct[0], conflict),
        "harmed": parts(~correct & correct[0], conflict),
        "seconds": [3.6 * t for t in scale],
        "perCorrect": [
            3.6 * t / n if n else None for t, n in zip(scale, hits, strict=True)
        ],
        "medianSeconds": [0.45 * t for t in scale],
        "p95Seconds": [0.765 * t for t in scale],
        "minSeconds": [0.1 * t for t in scale],
        "maxSeconds": [0.8 * t for t in scale],
        "peakMiB": peaks,
        "extraMiB": [p - 80 for p in peaks],
        "bestDirect": fastest,
        **gates,
        "superior": all(gates.values()),
    }


class DigitCheck(unittest.TestCase):
    def test_one_hit_gain_and_direct_controls(self):
        raw, args, frozen = fixture()
        for k in (1, 11, 22, 26, 29, 30, 31):
            saved = card(raw, args, fastest=k)
            with self.subTest(k=k):
                self.assertEqual(
                    [saved["hits"][i] for i in (8, 27, 28, 32)], [63, 64, 63, 62]
                )
                self.assertEqual(
                    check(raw, *args, saved, frozen), {**saved, "reproduced": True}
                )

    def test_ties_and_cost_limit(self):
        for k in (6, 19, 20, 21, 28):
            raw, args, frozen = fixture()
            raw["scores"][k] = raw["scores"][27]
            saved = card(raw, args, source=(k != 28), betterThanPrior=(k == 28))
            with self.subTest(k=k):
                self.assertFalse(check(raw, *args, saved, frozen)["superior"])
        for name in ("ns", "peak"):
            raw, args, frozen = fixture()
            saved = card(raw, args, cost=False)
            raw[name][27, 0] += 1
            if name == "ns":
                saved["seconds"][27] += 1e-9
                saved["perCorrect"][27] += 1e-9 / 64
                saved["medianSeconds"][27] += 0.5e-9
            else:
                saved["peakMiB"][27] += 1 / 2**20
                saved["extraMiB"][27] += 1 / 2**20
            self.assertFalse(check(raw, *args, saved, frozen)["superior"])

    def test_bitwise_switches_and_signed_zero(self):
        raw, args, frozen = fixture()
        saved = card(raw, args)
        for k, b, j in (
            (27, 0, 0),
            (28, 0, 1),
            (29, 0, 1),
            (30, 2, 1),
            (31, 0, 3),
            (32, 0, 1),
        ):
            s = raw["scores"].copy()
            s.view(np.uint32)[k, b, j, 0] ^= 1 << 31 if k == 32 else 1
            with self.subTest(k=k), self.assertRaises(ValueError):
                check({**raw, "scores": s}, *args, saved, frozen)

    def test_changed_trace_and_gates(self):
        raw, args, frozen = fixture()
        saved = card(raw, args)
        for key, i, j, col in (
            ("early", 8, 2, 0),
            ("h42", 9, 0, 0),
            ("vectors", 9, 2, 0),
            ("vectors", 10, 2, 0),
            ("diag", 8, 2, 0),
            ("diag", 8, 2, 1),
            ("diag", 9, 0, 4),
            ("diag", 10, 6, 2),
        ):
            bad = raw[key].copy()
            bad[i, 0, j, col] += 1
            with self.subTest(key=key, i=i), self.assertRaises(ValueError):
                check({**raw, key: bad}, *args, saved, frozen)
        # A forged pair can preserve opposition and still have a wrong scale.
        bad = raw["vectors"].copy()
        bad[8:10, 0, 2:4] *= 0.8
        with self.assertRaisesRegex(ValueError, "vectors"):
            check({**raw, "vectors": bad}, *args, saved, frozen)

    def test_masks_schedule_and_prior_validation(self):
        raw, args, frozen = fixture()
        saved = card(raw, args)
        for key in (
            "near",
            "boundary",
            "scores",
            "diag",
            "ns",
            "peak",
            "order",
            "planned",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: raw[key][:-1]}, *args, saved, frozen)
        with self.assertRaisesRegex(ValueError, "boundary"):
            check({**raw, "boundary": raw["near"]}, *args, saved, frozen)
        bad = raw["order"].copy()
        bad[0, 32] = 30
        with self.assertRaises(ValueError):
            check({**raw, "order": bad}, *args[:-1], bad, saved, frozen)
        for k in ("cost", "superior", "bestDirect", "improved", "source", "hits"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check(raw, *args, {**saved, k: "invalid"}, frozen)
