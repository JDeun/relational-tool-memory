import itertools
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_probe_ceiling import ceiling, sign_test


@unittest.skipIf(torch is None, "requires torch")
class Bounds(unittest.TestCase):
    def test_assignment_oracles(self):
        rng = np.random.default_rng(987173)
        layout = rng.permutation(32).reshape(8, 4)
        hits = rng.random((3, 8, 8)) < 0.6
        direct = {"full": {"hits": 56, "omissionHits": [49] * 8}}
        result = ceiling(hits, layout, direct, [56, 55])
        for mode, size in (("perPair", 2), ("perRow", 1)):
            actual = []
            for t in range(8):
                rows = hits.reshape(3, 8, 4, 2)[:, layout // 4 == t].reshape(
                    3, -1, size
                )
                total = max(
                    sum(int(rows[j, i].sum()) for i, j in enumerate(choices))
                    for choices in itertools.product(range(3), repeat=8 // size)
                )
                actual.append(total)
            self.assertEqual(actual, result[mode]["scenarioHits"])
            self.assertEqual(
                result[mode]["omissionGaps"], [sum(actual) - a - 49 for a in actual]
            )
        self.assertGreaterEqual(result["perRow"]["hits"], result["perPair"]["hits"])

    def test_signs_are_tool_blocks(self):
        for gaps, n in (
            ([0] * 8, 256),
            ([1] * 8, 1),
            ([-1] * 8, 256),
            ([8] + [0] * 7, 128),
        ):
            self.assertEqual(sign_test(gaps)["atLeast"], n)
