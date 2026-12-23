"""Synthetic checks for the conditional reader and its matched controls."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayanchorread_score as score

eq = np.testing.assert_array_equal


class AnchorReadScoreTest(unittest.TestCase):
    def setUp(self):
        index = np.arange(64)
        source = index % 2
        reports = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (64, 1, 1))
        target = reports[index, :, source]
        self.truth = {"source": source, "truth": reports, "target": target}
        self.ep = {"choice": source ^ (index % 4 == 1), "group": index % 3}
        self.pred = np.tile(target, (2, 7, 1, 1))
        self.pred[:, :, :, 1] ^= 1
        self.pred[:, 3] = target
        self.diagnostic = np.tile(target, (2, 4, 1, 1))
        self.diagnostic[:, 1, :16, 1:3] ^= 1
        self.diagnostic[:, 1, :3, 0] ^= 1
        self.diagnostic[:, 2, 2, :2] ^= 1
        self.lock = {"pred": self.pred, "intervention": self.diagnostic}
        labels = index % 8
        self.raw = []
        for kind in (bool, np.int64):
            gate = np.zeros((7, 64, 4), dtype=kind)
            gate[3, :10, 1:3] = 1
            self.raw.append(
                {
                    "timedGate": gate,
                    "arithmetic": labels,
                    "mathScores": np.repeat(np.eye(8)[labels, None], 2, axis=1),
                    "wallMs": np.full((7, 64, 4), 4.0),
                    "peakExtra": np.full((7, 64, 4), 50),
                    "mJ": np.tile([100, 1100], (7, 8, 1)),
                }
            )

    def result(self):
        return score.summarize(self.raw, self.ep, self.lock, self.truth)

    def test_report(self):
        inputs = {
            8927: {},
            8928: self.ep,
            8929: self.raw[0],
            8930: self.raw[1],
            8931: self.lock,
        }
        with (
            patch.object(score.data, "read", side_effect=inputs.__getitem__),
            patch.object(score.data, "PINS", {n: str(n) for n in inputs}),
            patch.object(score.data, "labels", return_value=self.truth),
        ):
            meta, out = score.report()
        self.assertEqual(meta["run"], 8932)
        self.assertEqual(meta["seed"], 892707)
        eq(out["hits"][0], [192, 192, 192, 256, 192, 192, 192])
        eq(out["byGroup"].sum(2), out["hits"])
        eq(out["byGroup"][0, 3], [88, 84, 84])
        eq(out["sourceHits"], 48)
        eq(out["changed"], [[0, 35, 2, 0]] * 2)
        eq(out["sensitivity"], [[32, 3]] * 2)
        eq(out["gateCounts"], [[20, 10, 0]] * 2)
        eq(out["externalChanged"], 64)
        eq(out["arithmeticHits"], 64)
        eq(out["delta"][:, 3], 0)
        eq(out["ci"][:, 0], 0.25)
        eq(out["wallMs"], 1024)
        eq(out["p95"], 4)
        eq(out["peak"], 50)
        eq(out["goodput"][:, 3], 250)
        eq(out["joulesPerCorrect"][:, 3], 8 / 256)
        for key in ("passed", "safety", "edit", "strong", "unique"):
            eq(out[key], [True, True], err_msg=key)

    def test_only_count_edited_in_triggered_subset(self):
        self.raw[0]["timedGate"][4] = True
        self.pred[0, 3, (0, 63), 2] ^= 1
        self.raw[1]["timedGate"][3] = 0
        eq(self.result()["gateCounts"], [[20, 10, 1], [0, 0, 0]])
        self.raw[1]["timedGate"][3, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            self.result()

    def test_observed_reexecution_is_own_flip_reference(self):
        self.diagnostic[0, 0, 0, 1] ^= 1
        self.diagnostic[1, 1, 1, 1] ^= 1
        out = self.result()
        eq(out["sensitivity"], [[31, 3], [31, 3]])
        eq(out["changed"][:, 0], [1, 0])
        eq(out["safety"], [False, True])
        eq(out["passed"], False)
        eq(out["edit"], True)

    def test_other_task_restore_and_arithmetic_safety(self):
        self.diagnostic[0, 2, 0, 0] ^= 1
        self.diagnostic[1, 3, 0, 0] ^= 1
        eq(self.result()["safety"], False)
        self.diagnostic[0, 2, 0, 0] ^= 1
        self.raw[0]["mathScores"][0] = np.eye(8)[[1, 2]]
        out = self.result()
        eq(out["arithmeticHits"][0], [63, 63])
        eq(out["arithmeticChanged"], [1, 0])
        eq(out["passed"], False)

    def test_paired_families_and_distinct_edit_cutoff(self):
        self.pred[:, 4] = self.truth["target"]
        self.pred[0, 4, [0, 1, 32, 33], 0] ^= 1
        self.pred[1, 4, [0, 2, 4, 6], 0] ^= 1
        out = self.result()
        eq(out["delta"][:, 4], 4 / 256)
        draws = np.random.default_rng(892707).integers(16, size=(4096, 16))
        for model, gains in enumerate((4 * (draws == 0), draws < 4)):
            eq(out["ci"][model, 4], np.quantile(gains.sum(1) / 256, [0.025, 0.975]))
        eq(out["passed"], True)
        eq(out["edit"], [False, True])
        eq(out["strong"], [False, True])

    def test_resource_ties_and_missing_energy(self):
        # Equal goodput with an unchanged p95 is insufficient for a strong win.
        self.raw[0]["wallMs"][1, :32] = 2
        self.raw[1]["mJ"][6, 1] = [-1, -1]
        out = self.result()
        eq(out["goodput"][0, 1], out["goodput"][0, 3])
        eq(out["joulesPerCorrect"][1, 6], -1)
        eq(out["strong"], [False, True])
        eq(out["unique"], False)
        self.raw[0]["wallMs"][1, 0, 0] += 0.01
        self.raw[1]["peakExtra"][3, 0, 2] += 1
        eq(self.result()["unique"], [True, False])
