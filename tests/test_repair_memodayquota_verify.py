"""Synthetic equal-quota replays, independent of the measured panel."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayquota_policy as policy
import rtm_repair_memodayquota_score as scoring
import rtm_repair_memodayquota_verify as verify


def example(k=32):
    p = np.arange(64)
    risk = p < k
    histories = np.tile([[1, 6, 1], [3, 0, 3]], (64, 1, 1))
    histories[risk & (p % 2 == 0), 1, 2] = 0
    changed = (risk & (p % 2 == 1)).astype(np.int64)
    obs = {"histories": histories, "changed": changed}
    routes = policy.allocate(histories, changed)
    rng = np.random.default_rng(184)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    source = p % 2
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    seq = np.stack([rng.permutation(4) for _ in p])
    ep = {"choice": source ^ (p % 7 == 0), "sequence": seq}
    target = np.take_along_axis(truth["target"], seq, axis=1)
    pred = np.zeros((6, 64, 4), dtype=np.int64)
    pred[0] = target ^ risk[:, None]
    pred[2] = 1 - pred[0]
    raw = {"wallMs": np.ones(pred.shape), "tokens": np.full(pred.shape, 40)}
    return obs, routes, ep, truth, pred, raw


class QuotaVerifyTest(unittest.TestCase):
    def replay(self, k, *, same_explicit=False):
        obs, routes, ep, truth, pred, raw = example(k)
        if same_explicit:
            pred[3] = pred[2]
        table, risk = verify.assignments(obs, routes)
        return verify.replay(table, risk, ep, raw, pred, truth)

    def test_balanced_panel_and_independent_gates(self):
        balanced = self.replay(32)
        self.assertEqual(balanced["hits"][4], 256)
        self.assertEqual(balanced["hits"][7], 128)
        self.assertLess(balanced["fidelity"][4], 256)
        np.testing.assert_array_equal(balanced["byGroupAgreement"][4], 64)
        self.assertTrue(balanced["passed"])
        self.assertTrue(balanced["unique"])
        same = self.replay(32, same_explicit=True)
        self.assertTrue(same["passed"])
        self.assertFalse(same["unique"])
        fixed = self.replay(64)
        self.assertFalse(fixed["passed"])
        self.assertTrue(fixed["unique"])

    def test_uniform_exact_without_replacement_and_fixed_bootstrap_quota(self):
        row = self.replay(1)
        # One exceptional policy has a 1/64 inclusion probability. Every
        # other policy gets its correct direct answer with probability 63/64.
        self.assertEqual(row["hits"][7], 4 * (1 + 63**2) / 64)
        self.assertEqual(row["ci"][0, 0], 1 / 64)
        self.assertEqual(self.replay(0)["hits"][7], 256)

    def test_ratio_of_totals_and_pinned_replay(self):
        for n in (0, 23, 64):
            with self.subTest(uncertain=n):
                obs, routes, ep, truth, pred, raw = example(n)
                raw["wallMs"][2, :n] = 7.25
                raw["tokens"][2, :n] += 19
                lock = {"pred": np.stack([pred, pred])}
                score = scoring.summarize(routes, ep, [raw, raw], lock, truth)
                snapshots = {
                    8853: obs,
                    8861: ep,
                    8862: raw,
                    8863: raw,
                    8864: lock,
                    8867: routes,
                    8868: score,
                }
                with (
                    patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
                    patch.object(
                        verify.notice, "read", side_effect=snapshots.__getitem__
                    ),
                    patch.object(
                        verify.live, "read", side_effect=snapshots.__getitem__
                    ),
                    patch.object(
                        verify.data, "read", side_effect=snapshots.__getitem__
                    ),
                    patch.object(verify.live, "labels", return_value=truth),
                ):
                    meta, result = verify.report()
                    self.assertEqual(meta["run"], 8869)
                    np.testing.assert_array_equal(result["reproduced"], True)
                    score["goodput"][1, 7] += 1
                    with self.assertRaisesRegex(AssertionError, "goodput"):
                        verify.report()

    def test_routing_cannot_be_reassigned_with_same_quota(self):
        obs, routes, *_ = example()
        routes["weights"][4, [0, 50]] = routes["weights"][4, [50, 0]]
        with self.assertRaisesRegex(AssertionError, "weights"):
            verify.assignments(obs, routes)

    def test_unrecognized_source_and_invalid_measurement(self):
        obs, routes, ep, truth, pred, raw = example()
        table, risk = verify.assignments(obs, routes)
        raw["wallMs"][1, 0, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "wallMs"):
            verify.replay(table, risk, ep, raw, pred, truth)
        obs["histories"][1, 1, 2] = 7
        with self.assertRaises(AssertionError):
            verify.assignments(obs, routes)
