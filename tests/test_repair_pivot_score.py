"""Synthetic utility and provenance checks for R6795."""

import unittest
from unittest.mock import call, patch

import numpy as np
import rtm_repair_pivot_score as grade


class PivotScore(unittest.TestCase):
    def setUp(self):
        self.m = np.zeros((2, 13, *grade.SHAPE))
        self.ref = np.zeros((2, 2, 4, *grade.SHAPE))
        self.edge = np.ones(grade.SHAPE)

    def test_signed_tickets_ties_and_paths(self):
        self.m[0, [0, 8], :, 0, 0, 0] = 5
        self.m[1, 3, :24, 1, 0, :] = -0.2
        self.edge[:, 1, 0] = -1
        self.ref[1, 1, 3] = -2
        out = grade.score(self.m, self.ref, self.edge)
        self.assertEqual(out["path"].shape, (2, 13, 2, 2, 16))
        self.assertEqual(out["referencePath"].shape, (2, 2, 4, 2, 2, 16))
        self.assertAlmostEqual(out["path"][0, 0, 0, 0, 0], 0.8275)
        self.assertAlmostEqual(out["rate"][0, 0, 0, 0], 0.61375 + 0.21375 / 16)
        self.assertAlmostEqual(out["rate"][1, 3, 1, 0], 0.61375 + 0.21375 / 2)
        self.assertAlmostEqual(out["referenceRate"][1, 1, 3, 0, 1], 0.4)
        self.assertAlmostEqual(out["referenceRate"][1, 1, 3, 1, 0], 0.8275)
        np.testing.assert_array_equal(out["sign"], np.sign(self.m))

    def test_rejects_wrong_shapes_bad_edges_and_failed_restoration(self):
        with self.assertRaises(ValueError):
            grade.score(self.m, self.ref[:, 0], self.edge)
        with self.assertRaises(ValueError):
            grade.score(self.m, self.ref, self.edge * 1.01)
        with self.assertRaises(ValueError):
            grade.score(self.m * np.nan, self.ref, self.edge)
        self.m[0, 8, 0] = 1
        with self.assertRaises(AssertionError):
            grade.score(self.m, self.ref, self.edge)

    def test_only_first_recovery_wording_and_two_conditions(self):
        pins = {n: str(n) for n in (6596, 6598, 6672, 6777, 6778, 6792, 6793, 6794)}
        prior = np.full((2, 7, 8, 2, 48, 4, 2, 16), np.nan)
        prior[:, 2:6, 0, 0, :, :2] = -1
        prior[1, 5, 0, 0, :, 1] = 1
        records = [
            {},
            {"margin": self.m[0]},
            {"margin": prior},
            {"margin": self.m[1]},
            {"margin": -prior},
            {"body": 42},
        ]
        edges = np.concatenate((self.edge, -self.edge), axis=1)
        with (
            patch.object(grade, "PINS", pins),
            patch.object(grade.io, "load", side_effect=records) as load,
            patch.object(grade.old, "targets", return_value=(edges,)) as targets,
        ):
            meta, out = grade.report()
        self.assertEqual(
            load.call_args_list[0], call(grade.src.file(6794, "verify"), "6794")
        )
        targets.assert_called_once_with({"body": 42})
        self.assertEqual(meta["freeze"], ["6792", "6793"])
        np.testing.assert_array_equal(out["edge"], self.edge)
        self.assertAlmostEqual(out["referenceRate"][0, 1, 3, 1, 0], 0.8275)
        self.assertAlmostEqual(out["referenceRate"][1, 1, 3, 1, 0], 0.4)
