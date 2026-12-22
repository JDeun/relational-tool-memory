"""Synthetic paired votes, direct comparisons and exact sign reversals for R7440."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_apimemo_verify as audit
from rtm_repair_apimemo_relation import features
from test_repair_apimemo_check import _fixture


def _panel():
    runs = []
    for i in range(32):
        rows = []
        for j in range(3):
            a = 10 * i + j + 1
            b = 1000 + a
            rows.append((repr((a, b)), repr(a), repr(b)))
        runs.append(rows)
    return {"rows": np.array(list(np.ndindex(32, 2, 2))), "runs": np.asarray(runs)}


def _perfect():
    votes = np.zeros((2, 32, 2, 2, 17), dtype=np.int8)
    votes[..., 4] = [1, -1]
    return {"votes": votes, "passed": np.ones(2, dtype=bool)}


class ApiMemoVerify(unittest.TestCase):
    def test_all_display_votes_and_relations(self):
        d = _panel()
        raw = [_fixture(), _fixture()]
        raw[1]["logits"] *= -1
        z = audit.decisions(d, raw)
        self.assertEqual(z["margin"].shape, (2, 32, 2, 2, 17))
        np.testing.assert_array_equal(z["passed"], True)
        for i, l, w in np.ndindex(32, 2, 2):
            left = 4 * i + 2 * l
            scores = raw[0]["logits"][:, left : left + 2]
            diagonal = scores[:, 0, 0] + scores[:, 1, 1]
            opposite = scores[:, 0, 1] + scores[:, 1, 0]
            stages = [0, *range(1 + w, 25, 2)]
            expected = (diagonal - opposite)[stages]
            actual = z["margin"][0, i, l, w, :13]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(
                z["votes"][1, i, l, w, :13], -np.sign(expected)
            )
        # Recompute a direct comparison by taking each dot product separately.
        for i, w in np.ndindex(32, 2):
            past, probe, request = d["runs"][i]
            links = np.stack(
                [
                    features(x, y)
                    for x, y in (
                        (past[0], past[1 + w]),
                        (probe[0], probe[1 + w]),
                        (past[0], past[2 - w]),
                    )
                ]
            )
            left = links @ features(request[0], request[1])
            right = links @ features(request[0], request[2])
            a, b, c = left - right
            expected = [a, b, (a + b) / 2, (c + b) / 2]
            np.testing.assert_allclose(
                z["margin"][:, i, :, w, 13:],
                np.tile(expected, (2, 2, 1)),
                rtol=0,
                atol=1e-12,
            )

    def test_exact_p_values_and_adjustment(self):
        d = np.array([4, -2, 7, -1, 3, 0, -2])
        keep = sum(np.dot(d, v) >= d.sum() for v in product((-1, 1), repeat=len(d)))
        wide = np.zeros(32, dtype=int)
        wide[[0, 1, 2, 15, 16, 17, 31]] = d
        self.assertEqual(audit._tail(wide), keep * 2**25)
        self.assertEqual(audit._tail(np.zeros(32, dtype=int)), 2**32)
        self.assertEqual(audit._tail(np.ones(32, dtype=int)), 1)
        counts = np.array([[1, 1, 2, 5, 5], [4, 8, 20, 2**31, 2**32]])
        expected = np.array([[10, 10, 16, 30, 30], [28, 32, 60, 2**32, 2**32]])
        np.testing.assert_array_equal(audit._holm(counts), expected / 2**32)

    def test_half_points_and_language_gate(self):
        z = _perfect()
        # Correct control choices in one language tie the primary method.
        z["votes"][:, :, 1, :, 0] = [1, -1]
        z["votes"][:, :, 1, :, 1] = [1, -1]
        z["passed"][1] = False
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["valid"][0], [False, True, True, True, True])
        np.testing.assert_array_equal(y["valid"][1], False)
        np.testing.assert_array_equal(y["score"][..., 0], 6)
        np.testing.assert_array_equal(y["score"][..., 4], 8)
        np.testing.assert_array_equal(y["domains"][..., 0], 0.75)
        np.testing.assert_array_equal(y["lang"][0, :, 0], [0.5, 1])
        np.testing.assert_array_equal(y["diff"][0, 0], [2, 2, 4, 4, 4])
        np.testing.assert_array_equal(y["omitted"][..., 0], 0.25)
        np.testing.assert_array_equal(y["exceed"], 1)
        np.testing.assert_array_equal(y["adjusted"], 10 / 2**32)

    def test_omit_one_and_domain_order(self):
        z = _perfect()
        z["votes"][:, 1:, :, :, 2] = [1, -1]
        z["votes"][:, :16, :, :, 3] = [-1, 1]
        y = audit.rebuild(z)
        np.testing.assert_array_equal(y["omitted"][:, 0, 2], 0)
        np.testing.assert_allclose(y["omitted"][:, 1:, 2], 0.5 / 31)
        np.testing.assert_array_equal(y["domains"][0, :, 3], [0, 0.5])
        self.assertFalse(y["valid"][:, 2].any())

    def test_detect_modified_saved_fields(self):
        y = audit.rebuild(_perfect())
        audit._check(y, y)
        for name, value in y.items():
            modified = value.copy()
            modified.flat[0] = (
                not bool(value.flat[0])
                if value.dtype.kind == "b"
                else value.flat[0] + 1
            )
            with self.subTest(field=name), self.assertRaises(AssertionError):
                audit._check({**y, name: modified}, y)
