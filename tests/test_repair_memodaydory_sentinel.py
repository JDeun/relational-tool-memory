"""Synthetic SQLite checks and independent enumeration of the sentinel identities."""

import unittest
from math import comb

import numpy as np
from rtm_repair_memodaydory_sentinelmath import certificate, verify
from rtm_repair_memodaydory_sentinelmeasure import controls, decide, measure


def worlds():
    rng = np.random.default_rng(5743)
    signs = np.array([-1, 1], np.int8)
    return {
        "old": rng.choice(signs, (2, 32)),
        "truth": rng.choice(signs, (2, 2, 32)),
        "cache": rng.choice(signs, (2, 3, 2, 2, 32)),
        "order": np.stack([rng.permutation(32) for _ in range(2)]),
        "route": np.arange(64).reshape(32, 2),
        "sentinel": controls(2, seed=5743),
    }


def frozen_plan():
    # Always query both copies in succession. Two agreements give a tie,
    # while a single disagreement suffices to reverse the historical sign.
    table, belief = {}, {}
    for state in np.ndindex(5, 5, 5):
        if sum(state) < 4:
            table[(0, 0, *state)] = 0
            table[(1, 0, *state)] = 1
            table[(0, 1, *state)] = 2
        elif sum(state) == 4:
            belief[(0, 0, *state)] = np.array([0.25, 0.25, 0.75, 0.5, 0.75, 0.75])
    return [None, table, None], belief


class SentinelTests(unittest.TestCase):
    def test_controls_share_draws(self):
        s = controls(64, seed=197)
        rng = np.random.default_rng(197)
        u = rng.integers(32, size=(64, 3))
        coin = rng.integers(2, size=64)
        self.assertEqual(s.shape, (64, 3, 2, 3))
        self.assertEqual(s.dtype, np.int8)
        for i, link, twin, key in np.ndindex(s.shape):
            high = (twin == 0, coin[i] == 0, twin == 1)[link]
            self.assertEqual(
                s[i, link, twin, key], -1 if u[i, key] < (12 if high else 1) else 1
            )

    def test_all_eight_probes_even_after_failure(self):
        old = np.ones(32, np.int8)
        order = list(reversed(range(32)))
        for arm in (2, 3, 4):
            start = 32 + 3 * (arm - 2)
            for failed in (start, start + 1, start + 2, None):
                seen = []

                def query(rep, site, seen=seen, failed=failed):
                    seen.append((site, rep))
                    return -1 if site < 32 or site == failed else 1

                log, pred = decide(query, old, order, None, None, arm)
                self.assertEqual(
                    seen, [(s, 0) for s in [*range(start, start + 3), *order[:5]]]
                )
                self.assertEqual(seen, [entry[:2] for entry in log])
                expected = np.ones(32, np.int8)
                if failed is None:
                    expected[order[:5]] = -1
                np.testing.assert_array_equal(pred, expected)
                np.testing.assert_array_equal(old, 1)

    def test_invalid_probes(self):
        for arm, action in ((-1, 0), (5, 0), (1, 1), (1, 2), (1, 3)):
            with self.assertRaises(ValueError):
                decide(
                    self.fail, [1] * 32, list(range(32)), {(0,) * 5: action}, {}, arm
                )
        for key in ("order", "sentinel"):
            bank = worlds()
            bank[key].fill(0)
            with self.assertRaises(ValueError):
                measure(bank, *frozen_plan())

    def test_sql_repair_and_rollback(self):
        bank = worlds()
        original = {key: value.copy() for key, value in bank.items()}
        raw = measure(bank, *frozen_plan(), seed=5749)
        rng = np.random.default_rng(5749)
        for idx in np.ndindex(2, 3, 2, 4):
            np.testing.assert_array_equal(raw["schedule"][idx], rng.permutation(5))
        for i, shared, twin, phase, arm in np.ndindex(2, 3, 2, 4, 5):
            idx = (i, shared, twin, phase, arm)
            order = bank["order"][i]
            truth = bank["truth"][i, twin]
            lookup = (
                bank["cache"][i, shared, twin]
                if phase % 2
                else np.stack((truth, truth))
            )
            expected = bank["old"][i].copy()
            copies = np.zeros(8, int)
            if arm == 0:
                sites = order[:8]
                replies = lookup[0, sites]
                expected[sites] = replies
            elif arm == 1:
                sites = order[:4].repeat(2)
                copies = np.tile([0, 1], 4)
                replies = lookup[copies, sites]
                changed = (lookup[:, order[:4]] != expected[order[:4]]).any(0)
                expected[order[:4][changed]] *= -1
            else:
                sites = np.r_[32 + 3 * (arm - 2) + np.arange(3), order[:5]]
                flags = bank["sentinel"][i, arm - 2, twin] if phase % 2 else np.ones(3)
                replies = np.r_[flags, lookup[0, order[:5]]]
                if flags.min() > 0:
                    expected[order[:5]] = replies[3:]
            for key, want in (
                ("site", sites),
                ("copy", copies),
                ("reply", replies),
                ("pred", expected),
            ):
                np.testing.assert_array_equal(raw[key][idx], want)
                self.assertEqual(raw[key].dtype, np.int8)
        for key, value in original.items():
            np.testing.assert_array_equal(bank[key], value)
        self.assertEqual(raw["ns"].shape, (2, 3, 2, 4, 5, 2))
        self.assertEqual(raw["pages"].shape, (2,))
        for key in ("ns", "pages"):
            self.assertEqual(raw[key].dtype, np.int64)
            self.assertTrue((raw[key] > 0).all())

    def test_certificate_from_binomial_counts(self):
        gains = []
        for k in range(9):
            # Advantage from choosing the lower error source, grouped by count.
            advantage = sum(
                comb(k, j) * max(0, 31 ** (k - j) - 12**j * 20 ** (k - j))
                for j in range(k + 1)
            )
            gains.append((8 - k) * 11 * advantage / (64 * 32**k))
        result = certificate()
        self.assertEqual(result["gains"], gains)
        self.assertEqual(result["bestK"], 3)
        self.assertEqual(result["linked"], max(gains))
        self.assertEqual(result["unlinked"], 0)
        self.assertEqual(result["reversed"], -max(gains))

    def test_crossed_identity(self):
        bank = worlds()
        pred = measure(bank, *frozen_plan())["pred"]
        bank["pred"] = pred
        old = np.broadcast_to(
            bank["old"][:, None, None, None, None, :], pred[..., :1, :].shape
        )
        correct = (
            np.concatenate([old, pred], axis=4)
            == bank["truth"][:, None, :, None, None, :]
        )
        sources = correct.sum(-1).mean((0, 2)).transpose(2, 0, 1)
        endpoints = np.array([[0, 32], [16, 9], [23, 7], [32, 0]])
        answers = []
        for conflict, invariant in endpoints:
            # Count all 64 endpoint outcomes against each individual source sign.
            varied = correct[..., None] == (np.arange(32) < conflict)
            stable = np.broadcast_to(np.arange(32) < invariant, varied.shape)
            hits = np.concatenate((varied, stable), axis=-1).sum(-2)
            answers.append(hits.mean((0, 2, 5)).transpose(2, 0, 1))
        summary = {
            "sourceHits": sources,
            "answers": np.stack(answers),
            "slope": [-0.5, 0, 7 / 32, 0.5],
        }
        check = verify(bank, endpoints, summary)
        self.assertTrue(check["reproduced"] and check["restored"])
        self.assertEqual(check["reversedHits"], [64, 25, 16, 0])
        with self.assertRaises(AssertionError):
            verify(bank, endpoints, {**summary, "answers": summary["answers"] + 0.01})
        with self.assertRaises(ValueError):
            verify(bank, np.array([[33, 0]]), summary)
        for phase in (2, 3):
            broken = pred.copy()
            broken[0, 0, 0, phase, 0, 0] *= -1
            with self.assertRaises(AssertionError):
                verify({**bank, "pred": broken}, endpoints, summary)
