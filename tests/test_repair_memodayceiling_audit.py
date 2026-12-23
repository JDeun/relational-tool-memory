"""Synthetic exhaustive tables with fixed errors, abstentions and ties."""

import unittest
from itertools import permutations

import numpy as np
from rtm_repair_memodayceiling_audit import audit


def _fixture():
    # Source columns by canonical policy and destination, repeated for each
    # language and family. Diagonal values deliberately do not follow them.
    decisions = np.tile(np.array([0, 1, 1, 0], dtype=np.uint8), 64)
    tables = np.indices((8, 8), dtype=np.uint8)[decisions]
    diagonal = np.arange(8)
    tables[:, diagonal, diagonal] = (diagonal + 1) % 8
    order = np.random.default_rng(490).permutation(256)
    pairs = np.array(list(permutations(range(8), 2)), dtype=np.int64)
    return tables, decisions, pairs, order


class CeilingAuditTest(unittest.TestCase):
    def test_fixed_errors_share_one_or_two_policy_pairs(self):
        tables, decisions, pairs, order = _fixture()
        # The first and third notices refer to the same destination.
        tables[[0, 1, 2]] = tables[[2, 3, 0]]
        pairs = pairs[[0, 1, 17, 17]]
        out = audit(tables[order], decisions[order], pairs, order)
        expected = 4 * np.array([[253, 253, 253, 256, 253], [126, 126, 126, 128, 126]])
        np.testing.assert_array_equal(out["hits"], expected, strict=True)
        self.assertEqual(out["fixedCount"].item(), 256)
        self.assertEqual(out["fixedWrong"].item(), 3)
        for key in ("fixedWrong", "fixedCount"):
            self.assertEqual(out[key].shape, ())
            self.assertEqual(out[key].dtype, np.int64)

    def test_source_votes_and_unrestricted_direct(self):
        tables, decisions, pairs, order = _fixture()
        # Start with third days. Give prompt 0 a 1:1 tie, prompt 1 all
        # abstentions, and prompt 2 a second-column majority by 2:1.
        for a, b in pairs:
            tables[:3, a, b] = next(day for day in range(8) if day not in (a, b))
        tables[0, 0, 1] = 0
        tables[0, 0, 2] = 2
        tables[2, 0, 1] = 1
        tables[2, 0, 2] = 2
        tables[2, 0, 3] = 0
        decisions[[0, 1, 4]] ^= 1
        out = audit(tables[order], decisions[order], pairs, order)
        self.assertEqual(out["fixedCount"], 253)
        self.assertEqual(out["fixedWrong"], 0)
        expected = 56 * np.array([[253, 255, 254, 253, 256], [126, 127, 126, 125, 128]])
        # Raw lookup gets three individual successes in those three prompts.
        # Only (0, 1) gets both policies right for the first destination.
        expected[:, 0] += (3, 1)
        np.testing.assert_array_equal(out["hits"], expected)

    def test_fixed_status_uses_even_unrequested_days(self):
        tables, decisions, pairs, order = _fixture()
        tables[0, 7, 3] = 3
        decisions[0] = 1
        out = audit(tables[order], decisions[order], pairs[:1], order)
        self.assertEqual(out["fixedCount"], 255)
        np.testing.assert_array_equal(out["hits"][0], [256, 256, 255, 255, 256])
        np.testing.assert_array_equal(out["hits"][1], [128, 128, 127, 127, 128])

    def test_malformed_inputs(self):
        args = _fixture()
        for idx, bad in (
            (0, args[0].astype(np.int64)),
            (0, np.full_like(args[0], 8)),
            (1, np.full_like(args[1], 2)),
            (2, args[2][:0]),
            (2, args[2][:, [0, 0]]),
            (2, args[2] - 1),
            (3, args[3] % 255),
        ):
            with self.assertRaises(ValueError):
                audit(*args[:idx], bad, *args[idx + 1 :])


if __name__ == "__main__":
    unittest.main()
