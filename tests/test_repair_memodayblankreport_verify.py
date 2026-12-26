"""Synthetic checks for matched blank reports and their additive cost."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayblankreport_policy as policy
import rtm_repair_memodayblankreport_score as score
import rtm_repair_memodayblankreport_verify as verify


def example():
    p = np.arange(64)
    choice = p % 2
    source = choice ^ (p % 9 == 0)
    rng = np.random.default_rng(402)
    reports = np.stack([rng.permutation([[0, 0], [0, 1], [1, 0], [1, 1]]) for _ in p])
    truth = {"source": source, "truth": reports, "target": reports[p, :, source]}
    display = np.stack([rng.permutation([0, 0, 1, 1]) for _ in p])
    obs = {"questions": np.full(64, "task?"), "display": display}
    scheduler = np.random.default_rng(888701)
    scores = np.zeros((6, 64, 2, 2, 2), dtype=np.float32)
    scores[..., 0, 0] = 5 * np.arange(6)[:, None, None] + [1, 2]
    scores[0, :, 1] = scores[0, :, 0]
    baseline = np.zeros((64, 8, 2, 4))
    for b in (0, 1):
        baseline[:, 0, b] = 1 + reports[:, :, b]
        baseline[:, 2, b] = 11 + 5 * b + display + reports[:, :, b]
    fixed = (baseline > 0).astype(np.int64)
    old = {
        "wallMs": np.full((5, 64, 4), 8.0),
        "timedPred": fixed[p, :, choice].transpose(1, 0, 2)[[0, 0, 2, 3, 1]],
    }
    wall = np.ones((6, 64)) + np.arange(6)[:, None]
    forwards = np.full((6, 64), 3)
    forwards[0] = 1
    raw = {
        "wallMs": wall,
        "cpuMs": wall / 4,
        "tokens": forwards * 100,
        "forwards": forwards,
        "peakExtra": forwards * 3000,
        "baseBytes": np.full((6, 64), 8000),
        "cacheBytes": (forwards - 1) * 1000,
        "mJ": np.tile([200, 1200], (6, 8, 1)),
        "order": np.stack([scheduler.permutation(6) for _ in range(8)]),
        "scores": scores,
    }
    return choice, obs, raw, old, baseline, fixed, truth


class BlankReportTest(unittest.TestCase):
    def setUp(self):
        self.choice, self.obs, self.raw, self.old, self.base, self.fixed, self.truth = (
            example()
        )

    def audit(self):
        adjusted = verify.decode(self.raw, self.obs["display"], self.base)
        return verify.audit(
            self.raw, self.old, self.choice, self.fixed, adjusted["pred"], self.truth
        )

    def test_full_archive_and_tampered_cost(self):
        raw = self.raw
        old = self.old
        calibrated = policy.policy(raw["scores"], self.obs["display"], self.base[:, :4])
        lock = {k: np.stack([v, v]) for k, v in calibrated.items()}
        fixed = np.stack([self.fixed, self.fixed])
        summary = score.summarize(
            [raw, raw],
            [old, old],
            self.choice,
            fixed[:, :, :4],
            lock["pred"],
            self.truth,
        )
        snapshots = {
            8873: {**self.obs, "reports": np.full((64, 4, 2), "sample")},
            8874: {"choice": self.choice},
            8875: old,
            8876: old,
            8877: {"pred": fixed, "margins": np.stack([self.base, self.base])},
            8887: self.obs,
            8888: {"order": raw["order"]},
            8889: raw,
            8890: raw,
            8891: lock,
            8892: summary,
        }
        with (
            patch.object(verify.data, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.data, "PINS", {k: str(k) for k in snapshots}),
            patch.object(verify.prior, "read", side_effect=snapshots.__getitem__),
            patch.object(verify.prior, "labels", return_value=self.truth),
        ):
            meta, result = verify.report()
            self.assertEqual(meta["run"], 8893)
            np.testing.assert_array_equal(result["passed"], True)
            np.testing.assert_array_equal(result["unique"], False)
            summary["estimatedWallMs"][0, 1] += 1
            with self.assertRaisesRegex(AssertionError, "estimatedWallMs"):
                verify.report()

    def test_offset_matches_both_order_and_source_strictly(self):
        decoded = verify.decode(self.raw, self.obs["display"], self.base)
        np.testing.assert_array_equal(decoded["offset"][:, 0], 1)
        np.testing.assert_array_equal(
            decoded["offset"][:, 2, 1], 16 + self.obs["display"]
        )
        np.testing.assert_array_equal(
            decoded["pred"][:, 2], self.truth["truth"].transpose(0, 2, 1)
        )
        self.raw["scores"][0, 2, 1, 0, 0] += 1
        with self.assertRaisesRegex(AssertionError, "direct repeat"):
            verify.decode(self.raw, self.obs["display"], self.base)

    def test_selected_cost_once_for_all_requests(self):
        row = self.audit()
        np.testing.assert_array_equal(row["wallMs"], [64, 128, 224, 352])
        np.testing.assert_array_equal(
            row["estimatedWallMs"] - row["oldWallMs"], [64, 64, 224, 352, 128]
        )
        self.assertEqual(row["joint"][1, 2], 256)
        self.assertEqual(row["fidelity"][1, 2], 256)
        self.assertLess(row["hits"][1, 2], 256)

    def test_unselected_energy_retained_separately(self):
        self.raw["mJ"][4, 1] = [0, 0]
        row = self.audit()
        np.testing.assert_array_equal(row["energyJ"], [8, 8, 8, 8, -1, 8])

    def test_tampered_call_count_or_leaked_report(self):
        self.raw["forwards"][5, 2] -= 1
        with self.assertRaises(AssertionError):
            verify.check_work(self.raw, self.raw["order"])
        with self.assertRaises(ValueError):
            verify.evidence(
                {**self.obs, "reports": self.base}, self.raw["order"], self.obs
            )

    def test_old_goodput_uses_measured_predictions(self):
        self.old["timedPred"][0] = self.truth["target"]
        row = self.audit()
        self.assertEqual(row["drift"][0], 128)
        self.assertEqual(row["oldGoodput"][0], 125.0)
        self.assertFalse(row["faster"][0])
