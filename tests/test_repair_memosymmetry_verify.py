"""R7676 synthetic checks. Independent single questions and canonical order."""

import unittest

import numpy as np
import rtm_repair_memosymmetry_verify as audit
from test_repair_memonumeric_verify import _fixture as numeric_fixture


def _fixture():
    d, raw = numeric_fixture()
    # One perfect and one inverted fixed-layout reader. The paired raw
    # margin has magnitude 2, below the inherited off margin of +5.
    for m, r in enumerate(raw):
        fixed = np.zeros((4, 1024, 2))
        for w, (left, right) in enumerate(np.ndindex(2, 2)):
            for offset, (lf, rf, rev) in enumerate(np.ndindex(2, 2, 2)):
                fixed[w, offset::8, 0] = 1 - 2 * (m ^ left ^ right ^ lf ^ rf ^ rev)
        r["fixedLogits"] = fixed
    return d, raw


class MemoSymmetryVerify(unittest.TestCase):
    def test_distinct_single_and_paired_metrics(self):
        d, raw = _fixture()
        vote, acc, brier = audit.decisions(d, raw)
        y = dict(
            audit.recount(vote),
            sideAccuracy=acc,
            brier=brier,
            single=np.array([[0.75, 0.25, 1.0], [0.75, 0.25, 0.0]]),
        )
        np.testing.assert_array_equal(y["expected"][:, 18:], [[0.5, 1], [0.5, 0]])
        np.testing.assert_array_equal(y["inconsistent"][:, 18:], [[1, 0]] * 2)
        np.testing.assert_array_equal(y["inconsistent"][:, [0, 1, 17]], 0)
        np.testing.assert_array_equal(y["expected"][:, [14, 15]], 0.5)
        np.testing.assert_array_equal(vote[0, 0, 1, :, 19], [-1, 1, 1, -1])
        np.testing.assert_array_equal(vote[0, 0, 1, :, 18], -1)
        z = {"vote": vote}
        audit.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, single=y["expected"][:, [14, 15, 19]]))
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, dict(y, inconsistent=1 - y["inconsistent"]))
        vote[0, 0, 0, 1, 18] *= -1
        with self.assertRaises(AssertionError):
            audit.verify(d, raw, z, y)

    def test_single_tie_is_a_distinct_orientation(self):
        d, raw = _fixture()
        trace = raw[0]["fixedLogits"]
        trace[0, :2, 0] = [1e-12, 0]
        vote, _, _ = audit.decisions(d, raw)
        y = audit.recount(vote)
        self.assertEqual(vote[0, 0, 0, 0, 19], 0)
        self.assertEqual(y["inconsistent"][0, 19], 1 / 512)
        self.assertEqual(y["groups"][0, 0, 19], 1 - 0.5 / 128)
        self.assertEqual(y["domain"][0, 0, 19], 1 - 0.5 / 1024)
        self.assertEqual(y["language"][0, 0, 19], 1 - 0.5 / 1024)
        self.assertEqual(audit._single(raw)[0, 2], 1 - 1 / 4096)
        # Four ties all agree. The same item in a different language need
        # not match, because that language has an independent comparison.
        trace[0, :8] = 0
        vote, _, _ = audit.decisions(d, raw)
        self.assertEqual(audit.recount(vote)["inconsistent"][0, 19], 0)
        self.assertEqual(audit._single(raw)[0, 2], 1 - 4 / 4096)

    def test_one_display_is_never_inferred_from_its_partner(self):
        d, raw = _fixture()
        raw[0]["fixedLogits"][0, :2, 0] = [10, 2]
        vote, _, _ = audit.decisions(d, raw)
        self.assertEqual(vote[0, 0, 0, 0, 19], 1)
        self.assertEqual(vote[0, 0, 0, 0, 18], 1)
        self.assertEqual(audit._single(raw)[0, 2], 1 - 1 / 4096)
        raw[0]["fixedLogits"][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)
        raw[0]["fixedLogits"] = np.zeros((4, 512, 2))
        with self.assertRaises(ValueError):
            audit.decisions(d, raw)


if __name__ == "__main__":
    unittest.main()
