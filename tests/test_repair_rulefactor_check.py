"""Synthetic checks of support, conditional averages and fallback behavior."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_rulefactor_check import _posterior, verify
from test_repair_ruleprobe_verify_programs import _OUT, _execute, _fixture


def _evidence(data):
    # On this fixture every requested outcome is determined by the direction
    # alone, so all ordered probes give the same direction-only and full score.
    before, after, swapped = data["score"][[0, 1, 4]]
    unchanged = np.stack((before, before), axis=1)
    updated = np.stack((after, swapped), axis=1)
    score = np.stack((unchanged, unchanged, updated, updated, updated), axis=-1)
    return {
        "observed": np.array([[_OUT[x] for x in row] for row in data["probes"]]),
        "score": np.repeat(score[None], 4, axis=0),
        "supported": np.ones((4, 128), bool),
        "survivors": np.repeat([[8], [8], [2], [2]], 16, axis=1),
    }


class RuleFactorCheck(unittest.TestCase):
    @patch("rtm_repair_ruleprobe_tools.execute", _execute)
    def test_four_worlds_all_directions_and_damage(self):
        data = _fixture()
        evidence = _evidence(data)
        self.assertLess(verify(data, evidence), 1e-12)
        data["index"] = np.column_stack((data["index"], np.arange(128)))
        self.assertLess(verify(data, evidence), 1e-12)
        for key, wrong in (
            ("observed", "?"),
            ("supported", False),
            ("survivors", 0),
            ("score", 0),
        ):
            bad = evidence[key].copy()
            bad.flat[0] = wrong
            with self.assertRaises(AssertionError):
                verify(data, {**evidence, key: bad})

    def test_likelihood_average_with_unequal_direction_sizes(self):
        # The matching first tool is from the rejected program, which still
        # receives the mean evidence of the first two candidates in method 2.
        matches = np.zeros((3, 2, 1), bool)
        matches[1, 0] = matches[2, 1] = True
        score, supported, survivors = _posterior(
            [(1, 1), (1, 1), (-1, -1)],
            [("x", "y"), ("x", "z"), ("y", "x")],
            ("x", "y"),
            matches,
        )
        self.assertEqual(survivors, 2)
        self.assertTrue(supported[0])
        np.testing.assert_allclose(score[0, 0, 0], [3 / 4, -1, 13 / 15, -1, -1])
        np.testing.assert_allclose(score[0, 1, 0], [3 / 4, -1, -1 / 15, -1, -1])

    def test_supported_tie_does_not_revert_to_prior(self):
        # A surviving candidate predicts the first result under both tools.
        # Only the rejected candidate can produce the second result.
        matches = np.zeros((2, 2, 2), bool)
        matches[0, :, 0] = True
        matches[1, 0, :] = True
        score, supported, survivors = _posterior(
            [(1, 1)] * 2, [("x", "x"), ("x", "z")], ("x", "x"), matches
        )
        self.assertEqual(survivors, 1)
        np.testing.assert_array_equal(supported, [True, False])
        np.testing.assert_allclose(score[..., 0, 0], 1 / 3)
        np.testing.assert_allclose(score[..., 0, 4], 0)
        np.testing.assert_allclose(score[..., 1, 3], 0)
        np.testing.assert_allclose(score[..., 1, 4], 1)

    def test_impossible_observation(self):
        score, supported, survivors = _posterior(
            [(1, 1)], [("x", "z")], ("x", "y"), np.array([[[True], [False]]])
        )
        self.assertEqual(survivors, 0)
        self.assertFalse(supported.any())
        np.testing.assert_allclose(score[..., 1:4], 0)
        np.testing.assert_allclose(score[..., 4], 1)
