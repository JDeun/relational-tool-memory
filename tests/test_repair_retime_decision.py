"""Synthetic eligibility, paired bootstrap and control checks for R6700."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_retime_decision as decision


class RetimeDecisionTest(unittest.TestCase):
    def setUp(self):
        # Model, seed, gate, trust, reader, style, world, population, path, metric.
        x = np.zeros((2, 2, 2, 2, 7, 4, 4, 2, 32, 4))
        x[..., 0] = 0.59
        x[:, :, :, :, 0, ..., 0] = 0.57
        x[:, :, 0, 1, 1, ..., 0] = 0.60
        x[:, :, 0, 0, 1, ..., 0] = 0.599
        x[:, :, 0, 0, 1, :, 0, ..., 0] = 0.601
        x[:, :, 0, 1, 1, ..., 1] = 0.010
        x[:, :, 0, 0, 1, ..., 1] = 0.009
        # Always-on is diagnostic, including when its controls would win.
        x[:, :, 1, :, 4, ..., 0] = 0.90
        self.metric = x
        self.correct = np.zeros((2, 2, 2, 2), int)
        self.correct[:, 0] = 3
        self.ordinary = np.full((2, 4), 24)
        self.ordinary[:, 0] = 0

    def result(self):
        return decision.decide(self.metric, self.correct, self.ordinary)

    def test_exact_boundaries_and_trace_axes(self):
        v = self.result()
        self.assertTrue(v["keep"] and v["screen"])
        self.assertEqual(v["mean"].shape, (2, 2, 2, 2, 7, 4, 2, 4))
        self.assertEqual(v["check"].shape, (2, 2, 2, 3))
        self.assertEqual(v["pass"].shape, (2, 2, 4, 2, 4))
        self.assertEqual(v["path"].shape, (2, 4, 2, 32, 4))
        np.testing.assert_allclose(v["center"], 0.001, rtol=0, atol=1e-13)
        np.testing.assert_allclose(v["interval"], 0.001, rtol=0, atol=1e-13)
        np.testing.assert_allclose(v["scenario"][:, 0, 0], -0.001, rtol=0, atol=1e-13)
        np.testing.assert_allclose(
            v["lead"],
            np.broadcast_to([0.03, 0.01, 0.01], v["lead"].shape),
            rtol=0,
            atol=1e-13,
        )

    def test_retention_checks_every_seed_and_population(self):
        for k, (scene, metric, step) in enumerate(
            ((1, 0, 0.0001), (2, 1, -0.0001), (0, 0, 0.0001))
        ):
            # Changing one old point affects retention, not the uniqueness test.
            idx = (1, 0, 0, 0, 1, slice(None), scene, 1, slice(None), metric)
            self.metric[idx] += step
            v = self.result()
            self.assertEqual(np.count_nonzero(~v["check"]), 1)
            self.assertFalse(v["check"][1, 0, 1, k])
            np.testing.assert_array_equal(v["modelKeep"], [True, False])
            self.assertFalse(v["keep"])
            self.assertTrue(v["screen"])
            self.metric[idx] -= step

    def test_lower_bound_must_be_strictly_positive(self):
        x = self.metric
        # Only one exceptional path contributes in each population. Many
        # resamples contain no exceptional path, yielding a zero lower bound.
        x[0, :, 0, 0, 1, :, 1:, :, :, 0] = 0.60
        x[0, :, 0, 0, 1, :, 1:, :, 0, 0] = 0.55
        v = self.result()
        self.assertTrue(v["check"].all())
        self.assertEqual(v["interval"][0, 0], 0)
        self.assertFalse(v["modelKeep"][0])
        self.assertTrue(v["modelKeep"][1])

    def test_best_direct_both_trust_rules_and_fixed_reader(self):
        with patch.object(decision, "REPS", 100):
            for trust, h in np.ndindex(2, 4):
                idx = (0, 1, 0, trust, h + 2, slice(None), 3, 0, slice(None), 0)
                self.metric[idx] = 0.591
                v = self.result()
                self.assertFalse(v["pass"][0, 1, 3, 0, 1])
                self.assertFalse(v["screen"])
                self.assertTrue(v["keep"])
                self.metric[idx] = 0.59
            self.metric[0, 1, 0, 0, 2, :2, 3, 0, :, 0] = 0.61
            self.metric[0, 1, 0, 0, 2, 2:, 3, 0, :, 0] = 0.57
            self.metric[0, 1, 0, 1, 3, :2, 3, 0, :, 0] = 0.57
            self.metric[0, 1, 0, 1, 3, 2:, 3, 0, :, 0] = 0.61
            self.metric[0, 1, 0, :, 4, :, 0, :, :, 0] = 0.8
            v = self.result()
            self.assertFalse(v["pass"][0, 1, 0, 0, 1])
            self.assertTrue(v["screen"])

    def test_gate_and_ordinary_checks_are_separate(self):
        with patch.object(decision, "REPS", 100):
            self.correct[1, 0, 1, 1] = 2
            self.ordinary[0, 0] = 1
            v = self.result()
            np.testing.assert_array_equal(v["intentPass"], [True, False])
            np.testing.assert_array_equal(v["generalPass"], [False, True])
            self.assertTrue(v["keep"])
            self.assertFalse(v["screen"])
            self.correct[:, 0] = 4
            self.ordinary[:, 0] = 0
            self.metric[1, 0, 0, 1, 1, :, 1, 1, :, 1] = 0.01001
            self.assertFalse(self.result()["pass"][1, 0, 1, 1, 3])

    def test_paired_resampling_is_by_population_and_parity(self):
        x = np.random.default_rng(11).normal(size=(2, 4, 2, 32, 4))
        x[1] = -x[0]
        x[:, 3] = -x[:, 1] - x[:, 2]
        with patch.object(decision, "REPS", 150):
            v = decision.bootstrap(x)
        rng = np.random.default_rng(670001)
        counts = [
            rng.multinomial(16, np.full(16, 1 / 16), size=(150, 2)) for _ in range(2)
        ]
        draws = []
        for i in range(150):
            parts = []
            for group, parity in np.ndindex(2, 2):
                paths = np.repeat(np.arange(parity, 32, 2), counts[parity][i, group])
                parts.append(np.take(x[:, :, group], paths, axis=2).mean(2))
            draws.append(np.mean(parts, 0))
        np.testing.assert_allclose(
            v["scenarioInterval"],
            np.percentile(draws, [2.5, 97.5], axis=0),
            rtol=0,
            atol=1e-13,
        )
        np.testing.assert_allclose(v["interval"], 0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(v["scenario"], x.mean((2, 3)), rtol=0, atol=1e-13)

    def test_report_uses_sealed_sources_and_rejects_bad_input(self):
        sources = {
            6678: {"correct": self.correct, "ordinary": self.ordinary},
            6698: {"metric": self.metric},
            6699: {},
        }
        pins = {n: str(n) for n in (*sources, 6697)}
        with (
            patch.object(decision, "PINS", pins),
            patch.object(
                decision.io, "load", side_effect=lambda path, key: sources[int(key)]
            ) as reader,
        ):
            meta, v = decision.report()
            self.assertEqual(meta["replicates"], 10000)
            self.assertEqual(meta["freeze"], "6697")
            self.assertTrue(v["keep"])
            reader.assert_any_call(decision.src.file(6699, "verify"), pins[6699])
        self.ordinary[0, 0] = 25
        self.assertRaises(ValueError, self.result)
        self.ordinary[0, 0] = 0
        self.metric.flat[0] = np.nan
        self.assertRaises(ValueError, self.result)
