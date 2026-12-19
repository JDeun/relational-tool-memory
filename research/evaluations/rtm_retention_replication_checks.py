"""Regression tests for the observation-only retention replication."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_retention_forecasts as plan
import rtm_retention_score as score


class RetentionReplication(unittest.TestCase):
    def test_soft_and_hard(self):
        q = np.array([0.0, 0.5, 0.75, 1.0])
        x = plan.forecasts(np.zeros(4), np.ones(4), q)
        np.testing.assert_array_equal(x[3], 1 - q)
        np.testing.assert_array_equal(x[4], [1, 1, 0, 0])
        with self.assertRaises(AssertionError):
            plan.forecasts(q, q, q * 2)

    def test_blind_until_reply(self):
        values = np.ones(64) * 0.5
        first = {
            "p": plan.forecasts(values, values, values).tolist(),
            "history": "shared",
            "steps": list(range(8, 16)),
            "replies": [0] * 8,
        }
        second = deepcopy(first)
        second["replies"][2] = 1
        phase = np.zeros(64, int)
        phase[10:20] = 2
        plan.validate_pair(first, second, phase)
        modified = values.copy()
        modified[9] = 0.1
        second["p"] = plan.forecasts(modified, values, values).tolist()
        with self.assertRaises(AssertionError):
            plan.validate_pair(first, second, phase)
        with self.assertRaises(AssertionError):
            plan.validate_pair(first, second, phase * 0)

    def test_orient_and_weight(self):
        phase = np.zeros((2, 4, 8, 2, 64), dtype=int)
        phase[..., 0, 6:20] = 1
        phase[..., 1, 6:20] = 2
        phase[..., 0, 20:] = 3
        phase[..., 1, 20:] = 4
        phase[:, :, ::2] = phase[:, :, ::2, ::-1].copy()
        gain = np.where(phase == 1, -0.05, 0.03)
        indices = (
            np.arange(2)[None, :, None, None],
            np.arange(4)[None, None, :, None],
            np.zeros((4, 2, 4, 8), int),
        )
        result = score.contrasts(gain, phase, indices)
        self.assertAlmostEqual(result["difference"]["gain"], 0.08)
        self.assertEqual(result["all"]["pairs"], 4096)
        self.assertAlmostEqual(result["all"]["gain"], gain.mean())
        self.assertEqual(result["rule"]["pairs"], 14 * 64)
        self.assertTrue(score.uniform(result["difference"]))
        self.assertFalse(score.uniform(result["rule"]))

    def test_timing_controls(self):
        q = np.array([0.25, 0.3, 1.0, 0.0])
        x = plan.forecasts(np.zeros(4), np.ones(4), q)
        const, lag = score.timing_controls(x)
        np.testing.assert_array_equal(lag, [1, 0.75, 0.7, 0])
        np.testing.assert_array_equal(const, np.full(4, 57 / 64))

    def test_full_layout(self):
        values = np.ones(64) * 0.5
        item = {
            "matched": [True, False] * 8,
            "cells": [{"p": plan.forecasts(values, values, values)}] * 16,
        }
        entries = {str(v): item for v in plan.versions}
        phase = np.zeros((16, 16, 64), int)
        phase[:, :, 6:20] = 1
        phase[:, :, 20:] = 3
        for i in (4, 12):
            phase[i : i + 4, :, 6:] += 1
        result = score.evaluate(entries, plan.versions, np.zeros_like(phase), phase)
        self.assertEqual(result["pass"], {"retention": False, "controller": False})
        self.assertEqual(result["divergentPairs"], 0)
