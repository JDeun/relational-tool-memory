"""Synthetic site-level changes and leave-one-scenario sensitivity."""

import json
import unittest

import numpy as np
from rtm_repair_memodaydory_recall_atlas import summarize


def example():
    layout = (np.arange(32, dtype=np.int64) * 13 + 7).reshape(8, 4) % 32
    yes = np.ones((8, 4, 2), np.bool_)
    scores = np.ones((10, 8, 4, 2), np.float32)
    return scores, yes, layout


class RecallAtlas(unittest.TestCase):
    def test_pair_and_endpoint_transitions(self):
        scores, yes, layout = example()
        # Entirely wrong to right, one right swapped, entirely right to
        # wrong, and zero right to one. Only two change pair completion.
        scores[0, layout == 0] = [-1, -1]
        scores[0, layout == 1] = [-1, 1]
        scores[2, layout == 1] = [1, -1]
        scores[2, layout == 2] = [-1, -1]
        scores[0, layout == 3] = [-1, -1]
        scores[2, layout == 3] = [1, -1]
        atlas = summarize(scores, yes, layout)
        self.assertEqual(json.loads(json.dumps(atlas)), atlas)
        change = atlas["comparisons"][0]
        self.assertEqual(change["fixed"], [4] + [0] * 7)
        self.assertEqual(change["lost"], [3] + [0] * 7)
        self.assertEqual(change["pairFixed"], [1] + [0] * 7)
        self.assertEqual(change["pairLost"], [1] + [0] * 7)
        self.assertEqual(len(change["changes"]), 7)
        self.assertEqual(atlas["comparisons"][2]["changes"], [])
        for k, item in enumerate(atlas["comparisons"]):
            self.assertEqual(item["path"], k)
            self.assertEqual(
                sum(item["fixed"]) - sum(item["lost"]),
                atlas["hits"][2] - atlas["hits"][k],
            )
            self.assertEqual(
                sum(item["pairFixed"]) - sum(item["pairLost"]),
                atlas["wholePairs"][2] - atlas["wholePairs"][k],
            )

    def test_unique_errors_and_strict_zero(self):
        scores, yes, layout = example()
        # Batch zero, pair zero has code 7: scenario 1, question 1, language 1.
        scores[2, 0, 0, 1] = -0.0
        yes[0, 1, 0] = False
        scores[:, 0, 1, 0] = 0
        scores[[2, 6], 0, 1, 0] = np.finfo(np.float32).smallest_subnormal
        scores[:, 3, 3, 0] = -1
        atlas = summarize(scores, yes, layout)
        self.assertEqual(atlas["uniqueCandidateErrors"], 1)
        self.assertEqual(atlas["uniqueVsDirect"], 2)
        self.assertEqual(len(atlas["candidateErrors"]), 3)
        self.assertEqual(atlas["candidateErrors"][-1]["correctPeers"], [])
        self.assertEqual(
            atlas["comparisons"][0]["changes"][0],
            {
                "batch": 0,
                "pair": 0,
                "scenario": 1,
                "question": 1,
                "language": 1,
                "endpoint": 1,
                "candidateMargin": -0.0,
                "previousMargin": 1.0,
                "target": True,
                "fixed": False,
            },
        )
        self.assertTrue(np.signbit(atlas["candidateErrors"][0]["candidateMargin"]))

    def test_leave_out_recounts_and_best_control_ties(self):
        scores, yes, layout = example()
        scores[0, layout == 0] = [0, 1]
        scores[3, layout == 4] = [1, 0]
        scores[2, layout == 8] = [0, 1]
        for k, code in ((4, 8), (7, 12), (8, 16)):
            scores[k, layout == code] = -1
        atlas = summarize(scores, yes, layout)
        self.assertEqual(atlas["direct"], [0, 3, 4, 7, 8])
        retained = atlas["leaveOneOut"]
        self.assertEqual(
            retained[0],
            {
                "omitted": 0,
                "candidateHits": 55,
                "directHits": [56, 55, 54, 54, 54],
                "advantage": [-1, 0, 1, 1, 1],
                "bestDirect": [0],
                "bestHits": 56,
                "vsBest": -1,
            },
        )
        self.assertEqual(retained[1]["bestDirect"], [3])
        self.assertEqual(retained[2]["bestDirect"], [4])
        self.assertEqual(retained[2]["vsBest"], 0)
        self.assertEqual(retained[5]["bestDirect"], [0, 3])
        flipped = summarize(scores[:, ::-1], yes[::-1], layout[::-1])
        self.assertEqual(flipped["leaveOneOut"], retained)

    def test_invalid_arrays_and_layout(self):
        for i, value in enumerate(example()):
            for invalid in (None, value.tolist(), value[:-1], value.astype(np.int32)):
                args = list(example())
                args[i] = invalid
                with self.subTest(i=i), self.assertRaises(ValueError):
                    summarize(*args)
        scores, yes, layout = example()
        for value in (np.nan, np.inf, -np.inf):
            bad = scores.copy()
            bad.flat[0] = value
            with self.assertRaises(ValueError):
                summarize(bad, yes, layout)
        for code in (-1, 32, layout.flat[1]):
            bad = layout.copy()
            bad.flat[0] = code
            with self.assertRaises(ValueError):
                summarize(scores, yes, bad)
