"""R7359. Synthetic histories with exact, partial, and rotated-only matches."""

import unittest
from unittest.mock import patch

import numpy as np
from rtm_repair_rulefresh_check import _partial, verify
from test_repair_ruleprobe_verify_programs import _X, _execute, _fixture


def _sample():
    data = _fixture()
    swap = np.random.default_rng(733905).integers(2, size=(16, 2))
    data["reindex"] = np.arange(16)[:, None] * 4 + np.arange(2) + 2 * swap
    data["example"][:3, 1] = ["011 021 033", "031 011 021", "999 999 999"]
    data["score"][..., :3] = 0
    data["soft"] = data["score"][0].copy()
    data["placebo"] = data["score"][0].copy()
    # Two first-tool matches and one second-tool match yield 3:1 credit.
    # Combining this with 7:1 receipt odds gives 22:10 or a margin of 3/8.
    data["soft"][:, 0] = [3 / 8, -3 / 8, 0, 0]
    data["placebo"][:, 1] = [3 / 4, -3 / 4, 0, 0]
    return data


class RuleFreshCheck(unittest.TestCase):
    @patch("rtm_repair_rulefresh_tools.execute", _execute)
    def test_shuffled_signs_partial_and_rotated_only(self):
        data = _sample()
        self.assertEqual(verify(data), 0)
        data["index"] = np.column_stack((data["index"], np.arange(128)))
        data["placebo"][0, 2] += 5e-13
        self.assertEqual(verify(data), 5e-13)

    @patch("rtm_repair_rulefresh_tools.execute", _execute)
    def test_corrupted_inputs_and_scores(self):
        data = _sample()
        for field in (
            "soft",
            "placebo",
            "score",
            "chosen",
            "reindex",
            "counts",
            "collision",
            "observed",
        ):
            broken = data[field].copy()
            broken.flat[0] = "bad" if field == "observed" else broken.flat[0] + 1
            with self.assertRaises(AssertionError):
                verify({**data, field: broken})

    def test_exact_tie_has_priority_over_partial_support(self):
        # Both sides produce the target once. The other left candidate
        # agrees in two positions, which must not break the exact tie.
        predictions = ("011 021 031", "999 999 999", "011 021 000")
        pairs = [(0, 1, (1, 1)), (2, 0, (1, 1))]
        with patch("rtm_repair_rulefresh_check._programs", return_value=predictions):
            scores = _partial(pairs, [(_X, predictions[0])], np.zeros((4, 1)))
        np.testing.assert_array_equal(scores, 0)

    def test_rotated_three_hits_have_seven_times_one_hit_mass(self):
        predictions = ("011 021 031", "011 999 999")
        with patch("rtm_repair_rulefresh_check._programs", return_value=predictions):
            scores = _partial([(0, 1, (1, 1))], [(_X, "031 011 021")], np.zeros((4, 1)))
        np.testing.assert_array_equal(scores[0], 0)
        np.testing.assert_allclose(scores[1], 0.75)
