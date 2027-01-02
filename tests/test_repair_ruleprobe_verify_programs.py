"""Synthetic ambiguous histories with hand-computed likelihood ratios."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_ruleprobe_verify_programs as check

_X = "11 12 13|21 22 23|31 32 33"
_Y = "41 42 43|51 52 53|61 62 63"
_Z = "51 12 43|21 62 33|71 92 83"
_OUT = {
    _X: ("011 021 031", "013 023 033"),
    _Y: ("041 051 061", "043 053 063"),
    _Z: ("051 021 071", "043 033 083"),
}


def _fixture():
    # Min and first coincide on both histories. Max and last also coincide.
    # On Z all four outputs differ, separating the four unordered pairs.
    history = np.array([(x, _OUT[x][j]) for j in (0, 1) for x in (_X, _Y)])
    probes = np.tile([_X, _Y, _Z, _Z], (16, 1))
    random = np.random.default_rng(733904).integers(4, size=16)
    chosen = np.stack((np.zeros(16, int), random, np.full(16, 2)), axis=1)
    observed = np.array(
        [[_OUT[x] for x in row] for row in np.take_along_axis(probes, chosen, axis=1)]
    )
    route = np.array(list(np.ndindex(8, 2, 8)))
    np.random.default_rng(7344).shuffle(route)
    query = np.array([(_X, _OUT[_X][i % 2]) for i in route[:, 2]])
    sign = 1 - 2 * (route[:, 2] % 2)
    # Every correct observation gives odds 4:1 on top of 7:1, 1:7 or 1:1.
    prior = [3 / 4, -3 / 4, 0, 0]
    probed = [27 / 29, -3 / 11, 3 / 5, 3 / 5]
    reversed_pair = [3 / 11, -27 / 29, -3 / 5, -3 / 5]
    expected = np.array([prior] + [probed] * 3 + [reversed_pair] * 3)
    return {
        "historyExample": np.tile(history, (16, 1)),
        "example": query,
        "index": route[:, :2],
        "probes": probes,
        "chosen": chosen,
        "observed": observed,
        "counts": np.full(16, 8),
        "collision": np.tile([64, 64, 16, 16], (16, 1)),
        "score": expected[..., None] * sign,
    }


def _execute(group, side, x):
    return _OUT[x][side]


class RuleProbePrograms(unittest.TestCase):
    def test_reductions_and_permutation(self):
        z = check._programs(_Z)
        self.assertEqual(len(z), 120)
        self.assertEqual(z[0], "012 021 071")
        self.assertEqual(z[12 + 5], "071 021 051")
        self.assertEqual(z[30], "043 033 083")
        self.assertEqual(z[36], "106 116 246")
        self.assertEqual(z[42], "039 041 021")
        self.assertEqual(z[48], "008 012 012")
        self.assertEqual(z[54], "035 039 082")
        self.assertEqual(z[60], "021 012 033")
        self.assertEqual(z[60 + 36], "143 166 159")
        for invalid in (_X[:-2] + "11", _X.replace("11", "09"), _X[:-3]):
            with self.assertRaises(ValueError):
                check._programs(invalid)

    def test_ambiguous_histories_and_tie_break(self):
        data = _fixture()
        with patch("rtm_repair_ruleprobe_tools.execute", _execute):
            self.assertLess(check.verify(data), 1e-12)
            data["index"] = np.column_stack((data["index"], np.arange(128)))
            self.assertLess(check.verify(data), 1e-12)
            for key in ("chosen", "counts", "collision", "observed", "score"):
                damaged = data[key].copy()
                damaged.flat[0] = "invalid" if key == "observed" else 99
                with self.assertRaises(AssertionError):
                    check.verify({**data, key: damaged})

    def test_unexplained_query_or_probe_is_neutral(self):
        data = _fixture()
        pairs = check._pairs(data["historyExample"][:4])
        outcomes, _ = check._design(data["probes"][0], pairs)
        observed = [("?", "?")] * 3
        scores = check._scores(
            pairs, outcomes, [0, 1, 2], observed, [(_X, "?"), (_X, _OUT[_X][0])]
        )
        self.assertFalse(scores[..., 0].any())
        self.assertFalse(scores[1:].any())
        self.assertAlmostEqual(scores[0, 0, 1], 0.75)

    def test_query_matching_both_outcomes_counts_twice(self):
        # In the first pair min and first both yield the requested output.
        # In the second pair only min does. Their equal masses produce 1/3.
        pairs = [(0, 12, (1, 1)), (0, 6, (1, 1))]
        outcomes = [[("tied", "tied")] * 2]
        scores = check._scores(
            pairs, outcomes, [0] * 3, [("tied", "tied")] * 3, [(_X, _OUT[_X][0])]
        )
        np.testing.assert_allclose(scores, 1 / 3)
