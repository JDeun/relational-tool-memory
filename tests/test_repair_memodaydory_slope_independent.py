"""Fabricated, shuffled scenarios for the independent post-seal recount."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_slope_independent import audit

DIRECT = [0, 3, 4, 5, 6, 8, 9, 10]


def fixture():
    layout = np.arange(32, dtype=np.int64).reshape(4, 8).T
    truth = np.indices((8, 8)).sum(0) % 2 == 0
    correct = np.where(truth, 1, -1).astype(np.float32)
    base = correct.copy()
    fixes = [(0, 0), (1, 2), (3, 4)]
    loss = 4, 6
    for pos in fixes:
        base[pos] *= -1
    scores = np.repeat(base[None], 11, axis=0)
    h = np.ones((*scores.shape, 3), np.float32)
    delta = np.zeros_like(h)
    amplitude = np.zeros_like(scores)
    gate = np.zeros((11, 8, 4), np.float32)
    for b, row in (*fixes, loss, (5, 0)):
        gate[2:8, b, row // 2] = 0.5
        amount = 1e-10 if b == 5 else 1 / 64
        amplitude[2:8, b, row : row + 2] = [amount, -amount]
    gate[2:8, 7, 3] = -1  # A polarity tie suppresses a gated write.
    delta[2, ..., 1] = amplitude[2]
    delta[7] = -delta[2]
    scores[2] = correct
    scores[2][loss] *= -1
    scores[2, 0, 1] *= 0.5
    scores[7, 3, 4] *= -1
    scores[7, 0, 1] *= -1

    # Keep single-nanosecond and single-byte differences beyond 2**53.
    ns = np.full((3, 11, 8), 2**54, np.int64)
    baseline = np.full_like(ns, 2**54)
    peak = baseline.copy()
    for r, j in np.ndindex(3, 11):
        gap = 0 if j == 2 else 100 * r + j + 1
        ns[r, j, 1] += gap
        peak[r, j, 2] += 2000 + gap
        baseline[r, j, 2] += 1990 + gap
        peak[r, j, 5] += 300 + 2 * gap
    return (
        {
            "bits": scores > 0,
            "final": scores,
            "h42": h,
            "delta": delta,
            "gate": gate,
            "amplitude": amplitude,
            "ns": ns,
            "peak": peak,
            "baseline": baseline,
        },
        truth,
        layout,
    )


class TestIndependent(unittest.TestCase):
    def test_paired_recount_and_funnel(self):
        raw, yes, layout = fixture()
        result = audit(raw, yes, layout)
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result, audit(raw, yes.reshape(8, 4, 2), layout))
        self.assertEqual(result["direct"], DIRECT)
        self.assertTrue(result["superior"])
        self.assertTrue(result["inactiveExact"])
        self.assertEqual(result["inactiveRows"], 54)
        self.assertEqual(
            result["funnel"],
            {
                "gatedPairs": 6,
                "activeRows": 10,
                "writtenRows": 8,
                "changedMargins": 5,
                "flips": 4,
                "gains": 3,
                "losses": 1,
            },
        )
        good = raw["bits"] == yes
        self.assertEqual(result["hits"], good.sum((1, 2)).tolist())
        self.assertEqual(
            result["both"], (good[:, :, ::2] & good[:, :, 1::2]).sum((1, 2)).tolist()
        )
        for j in (0, 3, 4, 5, 6, 7):
            actual = result["versus"][str(j)]
            self.assertEqual(actual["gains"], int((good[2] & ~good[j]).sum()))
            self.assertEqual(actual["losses"], int((~good[2] & good[j]).sum()))
            self.assertEqual(actual["flips"], actual["gains"] + actual["losses"])
        gaps = np.empty((8, 8), int)
        for s in range(8):
            omitted = np.repeat(layout // 4 == s, 2, axis=1)
            self.assertEqual(
                np.array(result["scenarioHits"])[:, s].tolist(),
                good[:, omitted].sum(1).tolist(),
            )
            retained = good[:, ~omitted].sum(1)
            gaps[:, s] = retained[2] - retained[DIRECT]
        self.assertEqual(result["leaveOneOutByDirect"], gaps.tolist())
        self.assertEqual(result["leaveOneOut"], gaps.min(axis=0).tolist())

    def test_all_72_resource_comparisons_and_ties(self):
        raw, yes, layout = fixture()
        margins = audit(raw, yes, layout)["resourceMargins"]
        expected = [[100 * r + j + 1 for j in DIRECT] for r in range(3)]
        self.assertEqual(margins["time"], expected)
        self.assertEqual(margins["peak"], expected)
        self.assertEqual(margins["extra"], (2 * np.array(expected)).tolist())
        for field, source, batch in (
            ("time", "ns", 1),
            ("peak", "peak", 2),
            ("extra", "peak", 5),
        ):
            raw, yes, layout = fixture()
            raw[source][1, 9, batch] = raw[source][1, 2, batch]
            if field == "peak":
                raw["baseline"][1, 9, batch] = raw["baseline"][1, 2, batch]
            result = audit(raw, yes, layout)
            self.assertFalse(result[field])
            self.assertFalse(result["superior"])
            for other in set(margins) - {field}:
                self.assertTrue(result[other])

    def test_leave_one_out_reselects_direct_and_accuracy_includes_reverse(self):
        raw, yes, layout = fixture()
        raw["bits"][4, 0, 0] ^= True
        raw["final"][4, 0, 0] *= -1
        result = audit(raw, yes, layout)
        self.assertTrue(result["accuracy"])
        self.assertFalse(result["robust"])
        self.assertEqual(min(result["leaveOneOut"]), 0)
        raw, yes, layout = fixture()
        for key in ("bits", "final"):
            raw[key][7] = raw[key][2]
        result = audit(raw, yes, layout)
        self.assertFalse(result["accuracy"])
        self.assertTrue(result["robust"])
        self.assertFalse(result["superior"])

    def test_inactive_margin_and_invalid_inputs(self):
        for j in (2, 7):
            raw, yes, layout = fixture()
            raw["final"][j, 7, 6] *= 0.99
            with self.assertRaisesRegex(ValueError, "Inactive"):
                audit(raw, yes, layout)
        raw, yes, layout = fixture()
        for args in (
            (raw, yes.astype(int), layout),
            (raw, yes, np.zeros_like(layout)),
            (dict(raw, bits=raw["bits"][:10]), yes, layout),
            (dict(raw, h42=raw["h42"].astype(float)), yes, layout),
            (dict(raw, amplitude=raw["amplitude"] * np.nan), yes, layout),
            (dict(raw, gate=np.zeros_like(raw["gate"])), yes, layout),
            (dict(raw, peak=np.zeros_like(raw["peak"])), yes, layout),
        ):
            with self.assertRaises(ValueError):
                audit(*args)
