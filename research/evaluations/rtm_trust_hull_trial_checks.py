"""Ensure auxiliary replication cannot issue outcomes without both publications."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_hull_trial as t


class Joint(unittest.TestCase):
    def test_reject_missing_aux(self):
        doc = {"primary": "one"}
        with (
            patch.object(t.aux, "verify", return_value=(doc, [])),
            patch.object(t.seal, "load", return_value=([], None, "one")),
            patch.object(t.trial, "publication", return_value="f" * 40) as original,
            patch.object(
                t, "verify_publication", side_effect=AssertionError("absent")
            ) as check,
            patch.object(t.trial.provider, "outcomes_for") as issue,
        ):
            with self.assertRaises(AssertionError):
                t.acquire("one", "not-published")
            original.assert_not_called()
            with self.assertRaisesRegex(AssertionError, "absent"):
                t.acquire("one", t.aux.digest(doc))
            check.assert_called_once_with("f" * 40)
            self.assertIs(t.trial.publication, original)
            issue.assert_not_called()

    def test_six_cases_required(self):
        y = np.zeros((8, 32, 64))
        valid = np.tile(np.arange(32) % 2 == 0, (8, 1))
        z = np.zeros((2, *y.shape))
        z[1] = 0.001
        r = {"upper": [0.001, 0.001], "limits": z, "explained": 0.99, "valid": True}
        doc = {"outputs": {m: {"bilinear": r.copy()} for m in t.seal.MODELS}}
        self.assertTrue(t.summary(doc, valid, y)["allBilinearExcluded"])
        y[4:, 1::2] = 1
        self.assertTrue(t.summary(doc, valid, y)["allBilinearExcluded"])
        y[4:, ::2] = 1
        self.assertFalse(t.summary(doc, valid, y)["allBilinearExcluded"])
        y[:] = 0
        doc["outputs"]["qwen-2b"]["bilinear"]["valid"] = False
        self.assertFalse(t.summary(doc, valid, y)["allBilinearExcluded"])
