"""Analytic feasibility patterns for the relay minimax certificate."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_coneproof import verify
from rtm_repair_memodaydory_epochpolicy import _advantage, _choices


def _fixture():
    bits, signs = (0, 1), (-1, 1)
    events = list(product(bits, bits, signs, signs, range(7)))
    layout = product(signs, signs, (0,), signs, range(3), range(3), (0, 1, 4), range(8))
    rows = np.array(list(layout), np.int64)
    epoch = {
        "events": np.array(events, np.int64),
        "decision": np.array(list(map(_choices, events)), np.int64).T,
        "rows": rows.copy(),
    }
    old, b, _, desired, _, _, _, angle = rows.T
    # On angle zero no write preserves B. Otherwise a late write can
    # choose only old A and an early one only the absolute negative sign.
    active = angle != 0
    late = active & (desired == old)
    early = active & (desired < 0)
    other = np.where(active, b, -b)
    pred = np.array(
        [
            [old, other],
            [-np.ones_like(old), other],
            [np.where(old < 0, old, desired), other],
            [desired, b],
        ],
        np.int64,
    ).transpose(0, 2, 1)
    raw = {"rows": rows, "reachable": late, "early": early, "pred": pred}
    # Use max(a,b) = (a+b+|a-b|)/2 with the independent policy verifier.
    advantage = sum(
        abs(sum(_advantage(reset, x, y, k, p) for p in (10, 15)))
        for _, reset, x, y, k in events
    )
    denominator = 8 * 16 * 16**8 * 864
    direct = (denominator + 864 * advantage) // 2
    # For the union, old A positive admits either sign. Old A negative
    # forces old A. A half of the geometries have each prior sign.
    rates = (
        denominator * 3 // 4 * 7 // 8,
        denominator // 2 * 7 // 8,
        (direct + denominator * 3 // 4) * 7 // 16,
        direct,
    )
    return raw, epoch, np.tile(np.array(rates, np.int64), (3, 1)), denominator


class ConeProof(unittest.TestCase):
    def test_exact_mixture_and_opposite_sign_fallback(self):
        args = _fixture()
        result = json.loads(json.dumps(verify(*args)))
        self.assertTrue(result["reproduced"] and result["historyInvariant"])
        self.assertTrue(result["mixtureVerified"])
        self.assertEqual(result["events"], 112)
        self.assertEqual(result["optimal"], args[2][0].tolist())
        self.assertEqual(result["denominator"], args[3])

    def test_reject_wrong_or_impossible_predictions(self):
        # First geometry has no legal B. In the next one both routes
        # must return negative, even when positive was requested.
        for arm, index, channel in (
            (0, 0, 1),
            (0, 217, 0),
            (1, 1, 1),
            (2, 865, 0),
            (3, 0, 0),
        ):
            with self.subTest(arm=arm, row=index):
                raw, epoch, counts, denominator = _fixture()
                raw["pred"][arm, index, channel] *= -1
                with self.assertRaises(ValueError):
                    verify(raw, epoch, counts, denominator)

    def test_reject_changed_policy_and_tallies(self):
        raw, epoch, counts, denominator = _fixture()
        for invalid in (denominator // 2, float(denominator)):
            with self.assertRaises(ValueError):
                verify(raw, epoch, counts, invalid)
        for world in range(3):
            altered = counts.copy()
            altered[world, 2] += 1
            with self.assertRaisesRegex(ValueError, "exact bound"):
                verify(raw, epoch, altered, denominator)
        epoch["decision"][3, 0] *= -1
        with self.assertRaisesRegex(ValueError, "historical"):
            verify(raw, epoch, counts, denominator)
        epoch["decision"][3, 56] *= -1
        with self.assertRaisesRegex(ValueError, "independent MAP"):
            verify(raw, epoch, counts, denominator)
