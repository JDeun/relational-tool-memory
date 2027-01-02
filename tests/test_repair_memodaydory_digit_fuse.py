"""Exercise the post-primary comparison without any measured questions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rtm_repair_memodaydory_digit_fuse import compare, report
from test_repair_memodaydory_digit_score import synthetic


def fixture():
    raw, (yes, _, _, _), _ = synthetic()
    return (raw["scores"], yes, raw["shared"], raw["near"], raw["boundary"])


class ConditionalControl(unittest.TestCase):
    def test_separate_masks_and_endpoints(self):
        args = fixture()
        scores, yes, *_ = args
        rows = compare(*args)
        self.assertEqual(
            [len(r["activePairIndices"]) for r in rows], [4, 4, 8, 8, 8, 8]
        )
        self.assertEqual([r["fixedMean"] for r in rows], [None, None, 29, 30, 31, 32])
        self.assertEqual(rows[0]["candidate"]["unchanged"]["minErrorsFull"], 0)
        for r in rows:
            for name, idx in (("average", r["fixedMean"]), ("unchanged", r["source"])):
                if idx is None:
                    continue
                pred = scores[idx] > 0
                for goal, expected in (
                    ("truth", yes),
                    ("candidate", scores[r["destination"]] > 0),
                ):
                    errors = pred != expected
                    self.assertEqual(r[goal][name]["minErrorsFull"], errors.sum())
                    self.assertEqual(
                        r[goal][name]["minPairErrorsFull"], errors.any(-1).sum()
                    )

    def test_corrupt_groups_means_and_unchanged_rows(self):
        scores, yes, shared, near, boundary = fixture()
        with self.assertRaises(ValueError):
            compare(scores, yes, shared, near, near)
        for idx, mask in (
            (29, shared),
            (30, near),
            (31, boundary),
            (32, near),
            (27, boundary),
            (28, near),
        ):
            s = scores.copy()
            s[idx, mask] += 1
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                compare(s, yes, shared, near, boundary)

    def test_certificate_uses_original_pair_indices(self):
        scores, yes, shared, near, boundary = fixture()
        scores[27, near] = [1, -1]
        scores[28, near] = [1, -1]
        r = compare(scores, yes, shared, near, boundary)[0]
        self.assertEqual(r["candidate"]["joint"]["minErrorsFull"], 4)
        first = int(np.flatnonzero(near)[0])
        self.assertEqual(r["candidate"]["jointWitness"], [[first, 0], [first, 1]])

    def test_cannot_read_prior_to_primary_verification(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "detail.json").write_text(
                '{"seal":"abc","crossing":{"restored":true}}'
            )
            with (
                patch("rtm_repair_memodaydory_digit_score.report", return_value={}),
                self.assertRaises(ValueError),
            ):
                report(root, "abc")
            with self.assertRaises(ValueError):
                report(root, "xyz")
