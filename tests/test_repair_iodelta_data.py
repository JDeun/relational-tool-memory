import unittest

import numpy as np
import rtm_repair_iodelta_bank as bank
import rtm_repair_iodelta_data as p


class MatchedExamples(unittest.TestCase):
    def test_pairs(self):
        _, r = p.report()
        for prefix, request in [
            ("history", "history"),
            ("calibration", "calibration"),
            ("", "prompt"),
        ]:
            idx = r[prefix + "Index" if prefix else "index"]
            io = r[prefix + "Example" if prefix else "example"]
            for g, lang, v in np.ndindex(8, 2, 2):
                rows = np.where((idx[:, [0, 1, 3]] == [g, lang, v]).all(-1))[0]
                a, b = rows
                self.assertEqual(io[a, 0], io[b, 0])
                self.assertNotEqual(io[a, 1], io[b, 1])
                self.assertEqual(
                    r[request][a, 0].split("`")[::2], r[request][b, 0].split("`")[::2]
                )

    def test_repetition(self):
        old = {"inputs": np.array(["xx"]), "example": np.array([["xy", "zz"]])}
        with self.assertRaises(ValueError):
            p.disjoint(old, bank.SUPPORT, bank.SUPPORT)

    def test_canonical_equivalents(self):
        old = {"inputs": np.array(["NOE\u0308L"]), "example": np.array([["xy", "zz"]])}
        with self.assertRaises(ValueError):
            p.disjoint(old, bank.SUPPORT)
