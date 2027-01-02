"""Synthetic 27-path scorecards, with finite, nonzero gap writes."""

import unittest

import numpy as np
from rtm_repair_memodaydory_divide_check import check
from test_repair_memodaydory_repeat_check import fixture as previous


def fixture():
    raw, (yes, conflict, english, _) = previous()
    order = np.stack([np.roll(np.arange(27, dtype=np.int64), i) for i in range(8)])
    raw["order"] = order.copy()
    signal, numeric = raw["signal"], raw["numeric"]
    s = raw["scores"] = np.pad(raw["scores"], ((0, 9), (0, 0), (0, 0), (0, 0)))
    s[7, numeric & signal] *= -1
    s[8, numeric & conflict] *= -1
    s[9] = np.where(signal[..., None], s[7], s[8])
    s[10] = np.where(signal[..., None], s[8], s[7])
    s[18] = np.where((signal & ~numeric)[..., None], s[7], s[8])
    s[19:22] = s[8]
    for idx, src in enumerate((17, 11, 12), 24):
        s[idx] = np.where(numeric[..., None], s[2], s[src])
    active = signal.repeat(2, axis=1)
    for key in ("early", "h42", "vectors", "diag"):
        old = raw[key]
        capture = raw[key] = np.concatenate((old, old), axis=0)
        capture[4] = np.where(
            (signal & ~numeric).repeat(2, axis=1)[..., None], old[0], old[1]
        )
        capture[5:] = old[1]

    x = raw["xend"] = np.zeros((8, 8, 3072), np.float32)
    x[:, ::2, 0] = x[:, 1::2, 1] = 1
    raw["report"] = x.copy()
    raw["gap"] = np.full((5, 8, 4), np.sqrt(2), np.float32)
    raw["cap"] = np.full((5, 8, 4), 0.05, np.float32)
    raw["cap"][3:] *= 2.5
    frozen = {
        "sigma": np.array([2.5], np.float32),
        "w12": np.zeros((3073, 4), np.float32),
        "v12": np.eye(4, 3072, dtype=np.float32),
        "w10": np.zeros((3073, 1), np.float32),
        "w7": np.zeros((6145, 1), np.float32),
        "v10": np.ones((1, 1), np.float32),
        "v7": np.ones((1, 1), np.float32),
    }
    frozen["w12"][0, 0] = frozen["w10"][0, 0] = 1 / 32
    frozen["w7"][0, 0] = 1 / 64
    frozen["w7"][3072, 0] = 1 / 128
    soft = 1 / np.sqrt(2 + 1 / 256)
    plan = raw["planned"] = np.zeros((3, *x.shape), np.float32)
    for j, value in enumerate((soft / 32, soft / 32, 1 / 64)):
        plan[j, :, ::2, 0] = signal * value
    plan[:, :, 1::2] = -plan[:, :, ::2]
    plan[1] *= -1
    raw["post"] = np.where(active[..., None], x + plan, x)
    raw["early"][5:] = raw["post"] - x
    margins = raw["margins"] = np.stack([s[2].reshape(8, 8)] * 2)
    adj = raw["adjustment"] = np.zeros_like(margins)
    adj[0, :, ::2] = signal * (soft / 32)
    adj[1, :, ::2] = signal * (soft / 64 + 1 / (128 * np.sqrt(2)))
    adj[:, :, 1::2] = -adj[:, :, ::2]
    s[22:24] = (margins + adj).reshape(2, 8, 4, 2)
    return raw, (yes, conflict, english, order), frozen


def card(raw, args, fastest=22, **flags):
    yes, conflict, english, _ = args
    good = (raw["scores"] > 0) == yes
    hits = good.sum((1, 2, 3)).tolist()

    def split(rows, mask):
        return [[int(row[mask].sum()), int(row[~mask].sum())] for row in rows]

    scale = [11] * 27
    scale[fastest], scale[18] = 10, 21
    raw["ns"] = np.outer(np.array(scale, np.int64) * 10**8, [4, 8, 2, 1, 7, 5, 6, 3])
    peaks = [100] * 27
    peaks[18] = 105
    raw["peak"] = np.tile(np.array(peaks, np.int64)[:, None] * 2**20, (1, 8))
    raw["baseline"] = np.full((27, 8), 80 * 2**20, np.int64)
    raw["peak"][:, 1] -= 2**20
    raw["baseline"][:, 1] -= 4 * 2**20
    gates = dict.fromkeys(
        ("cost", "moreCorrect", "improved", "source", "betterThanPrior"), True
    )
    gates.update(flags)
    return {
        "hits": hits,
        "byType": split(good, conflict),
        "language": split(good, english),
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
        "bestDirect": fastest,
        **gates,
        "superior": all(gates.values()),
    }


class DivideCheck(unittest.TestCase):
    def test_reference_and_fastest_control(self):
        raw, args, frozen = fixture()
        for k in (1, 16, 17, 22, 23, 24, 25, 26):
            saved = card(raw, args, fastest=k)
            with self.subTest(k=k):
                self.assertEqual(saved["hits"][18], 64)
                self.assertEqual(
                    check(raw, *args, saved, frozen), {**saved, "reproduced": True}
                )

    def test_gate_against_nine_and_gap_ties(self):
        for flips in (1, 2):
            raw, args, frozen = fixture()
            s = raw["scores"]
            signal = raw["signal"]
            s[7, raw["numeric"] & signal] = s[8, raw["numeric"] & signal]
            s[7, 0, 0, :flips] *= -1
            s[9] = np.where(signal[..., None], s[7], s[8])
            saved = card(raw, args, improved=(flips == 2))
            self.assertEqual(check(raw, *args, saved, frozen)["superior"], flips == 2)
        for k in (19, 20, 21):
            raw, args, frozen = fixture()
            raw["scores"][k] = raw["scores"][18]
            saved = card(raw, args, betterThanPrior=False)
            self.assertFalse(check(raw, *args, saved, frozen)["superior"])

    def test_group_drop_and_cost_boundary(self):
        raw, args, frozen = fixture()
        # A net gain on changing pairs cannot buy a loss on the invariant ones.
        s = raw["scores"]
        mask = raw["signal"] & raw["numeric"] & ~args[1]
        s[7, mask] *= -1
        s[9, mask] = s[7, mask]
        s[8, 0, 1, 0] *= -1
        s[10, 0, 1, 0] *= -1
        s[18, 0, 1, 0] *= -1
        saved = card(raw, args, improved=False, cost=False)
        self.assertFalse(check(raw, *args, saved, frozen)["superior"])
        for key in ("peak", "ns"):
            raw, args, frozen = fixture()
            saved = card(raw, args, cost=False)
            raw[key][18, 0] += 1
            if key == "peak":
                saved["peakMiB"][18] += 1 / 2**20
            else:
                saved["seconds"][18] += 1e-9
                saved["perCorrect"][18] += 1e-9 / 64
                saved["medianSeconds"][18] += 0.5e-9
            self.assertFalse(check(raw, *args, saved, frozen)["superior"])

    def test_switches_and_trace_mutations(self):
        raw, args, frozen = fixture()
        saved = card(raw, args)
        for path in (18, 19, 20, 21, 22, 23, 24, 25, 26):
            s = raw["scores"].copy()
            s[path, 2, 1, 0] *= 2
            with self.subTest(path=path), self.assertRaises(ValueError):
                check({**raw, "scores": s}, *args, saved, frozen)
        for key in ("early", "diag", "h42", "vectors"):
            for idx in (4, 5, 6, 7):
                a = raw[key].copy()
                a[idx, 2, 2, 0] += 1
                with self.subTest(key=key, idx=idx), self.assertRaises(ValueError):
                    check({**raw, key: a}, *args, saved, frozen)
        for key in (
            "gap",
            "cap",
            "xend",
            "report",
            "planned",
            "post",
            "adjustment",
            "margins",
        ):
            bad = raw[key].copy()
            bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: bad}, *args, saved, frozen)

    def test_malformed_data_and_unknown_schedule(self):
        raw, args, frozen = fixture()
        saved = card(raw, args)
        for key, value in raw.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**raw, key: value[:-1]}, *args, saved, frozen)
        for key, value in frozen.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *args, saved, {**frozen, key: value[:-1]})
        for key in (
            "hits",
            "betterThanPrior",
            "cost",
            "source",
            "bestDirect",
            "superior",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(raw, *args, {**saved, key: "invalid"}, frozen)
        bad = raw["order"].copy()
        bad[0, -1] = 25
        with self.assertRaises(ValueError):
            check({**raw, "order": bad}, *args[:-1], bad, saved, frozen)
