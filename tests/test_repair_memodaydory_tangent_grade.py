"""Toy paired exits, threshold ties, deferrals and isolated sign changes."""

import json
import unittest
from copy import deepcopy

import numpy as np
from rtm_repair_memodaydory_tangent_grade import summarize, verify


def panel():
    truth = np.array(
        [
            [1, 0],
            [1, 0],
            [1, 0],
            [0, 1],
            [0, 1],
            [1, 1],
            [1, 1],
            [0, 1],
        ],
        dtype=bool,
    )
    scores = np.zeros((2, len(truth), 2, 3))
    scores[:, 0, :, 0] = [0.25, 0]
    scores[:, 0, :, 1] = [0, -0.25]
    scores[:, 7, :, 0] = [-0.4, -0.2]
    scores[:, 7, :, 1] = [0, 0.01]
    scores[:, 1:7, :, 2] = [
        [-0.1, 0.1],
        [0.1, 0.1],
        [0, 0.1],
        [0.1, 0.1],
        [0.1, -0.1],
        [0.1, -0.1],
    ]
    scores[0, 1:7, :, 1] = [
        [0.1, -0.1],
        [-0.15, 0.15],
        [0.1, 0],
        [-0.1, 0.1],
        [-0.25, 0.25],
        [-0.25, 0.25],
    ]
    scores[1, 1:6, :, 1] = [0.25, -0.25]
    scores[1, 6, :, 1] = [-0.24, 0.24]
    allowed = np.zeros(scores.shape[:3], bool)
    allowed[:, 1:7] = True
    return scores, allowed, truth


class TestTangentGrade(unittest.TestCase):
    def test_all_transition_counts(self):
        args = panel()
        report = summarize(*args)
        self.assertTrue(verify(*args, json.loads(json.dumps(report))))
        base, arm = report
        self.assertEqual(base["exits"], [2, 5, 9])
        self.assertEqual(base["earlyHits"], [2, 3])
        self.assertEqual(base["eligibleWrong46"], 2)
        self.assertEqual(base["work"], 101)
        self.assertEqual(base["hits"], 9)
        self.assertEqual(base["both"], 2)
        self.assertEqual(base["new46"], [0, 0])
        self.assertEqual(
            arm,
            {
                "hits": 9,
                "both": 3,
                "exits": [2, 11, 3],
                "earlyHits": [2, 6],
                "work": 71,
                "eligible": 12,
                "eligibleHits": 6,
                "eligible46": 10,
                "eligibleWrong46": 5,
                "fixed": 5,
                "lost": 5,
                "fixedAt46": 4,
                "lostAt46": 4,
                "fixed46": 1,
                "lost46": 1,
                "readoutRows46": 14,
                "readoutHits46": 8,
                "readoutFixed46": 3,
                "readoutLost46": 3,
                "changedSign46": 6,
                "new46": [4, 4],
                "sameSignNew46": [2, 2],
                "changedSignNew46": [2, 2],
            },
        )

    def test_weak_partner_is_never_forced_out(self):
        weak = np.nextafter(0.25, 0)
        scores = np.array([[[[0.25, -1, -1], [weak, -weak, 0]]]])
        allowed = np.zeros((1, 1, 2), bool)
        truth = np.array([[True, False]])
        report = summarize(scores, allowed, truth)
        self.assertTrue(verify(scores, allowed, truth, report))
        self.assertEqual(report[0]["exits"], [1, 0, 1])
        self.assertEqual(report[0]["work"], 9)
        self.assertEqual(report[0]["both"], 1)
        self.assertEqual(report[0]["eligible"], 0)

    def test_permutation_and_independent_eligibility(self):
        s, a, t = panel()
        a[0] = False
        report = summarize(s, a, t)
        self.assertTrue(verify(s, a, t, report))
        self.assertEqual(report[0]["eligible"], 0)
        self.assertEqual(report[1]["eligible"], 12)
        self.assertEqual(
            summarize(s[:, ::-1, ::-1], a[:, ::-1, ::-1], t[::-1, ::-1]), report
        )
        repeated = s[[0, 1, 1]]
        masks = a[[0, 1, 1]]
        self.assertTrue(verify(repeated, masks, t, report + [report[1]]))

    def test_verifier_rejects_corrupt_fields(self):
        args = panel()
        report = summarize(*args)
        for arm in range(2):
            for key, value in report[arm].items():
                damaged = deepcopy(report)
                if isinstance(value, list):
                    damaged[arm][key][-1] += 1
                else:
                    damaged[arm][key] += 1
                with self.assertRaises(ValueError):
                    verify(*args, damaged)
        for bad in (
            None,
            report[:1],
            [report[0], {}],
            [dict(report[0], fixed=False), report[1]],
            [dict(report[0], new46=[False, False]), report[1]],
        ):
            with self.assertRaises(ValueError):
                verify(*args, bad)

    def test_malformed_and_ineligible(self):
        s, a, t = panel()
        partial = a.copy()
        partial[0, 1, 1] = False
        strong = a.copy()
        strong[:, 0] = True
        for args in (
            (None, a, t),
            (s[:0], a[:0], t),
            (s[:, :0], a[:, :0], t[:0]),
            (s[..., :2], a, t),
            (s.astype(np.float32), a, t),
            (s * np.nan, a, t),
            (s, partial, t),
            (s, strong, t),
            (s, a[0], t),
            (s, a, t[0]),
            (s, a.astype(int), t),
            (s, a, t.astype(int)),
        ):
            with self.assertRaises(ValueError):
                summarize(*args)
            with self.assertRaises(ValueError):
                verify(*args, [])
