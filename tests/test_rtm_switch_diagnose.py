import unittest
from itertools import product

from rtm_switch_diagnose import COMPARE, KINDS, ORDER, compose, decode, diagnostic


def answer(s):
    return [r.index(s) for r in ORDER]


class DiagnoseTest(unittest.TestCase):
    def test_no_trivial_copies(self):
        self.assertEqual(decode([1, 2]), (2, 2))
        self.assertEqual(compose((1, 1), (2, 2), 0), 3)
        self.assertEqual(compose((1, 1), (2, 2), 1), 0)
        for donor in ((0, 0), (1, 1), (3, 3), (2, 1)):
            self.assertIsNone(compose((1, 1), donor, 0))

    def test_decomposition(self):
        rows = []
        for k, g, s, a in product(KINDS, range(4), range(4), range(2)):
            target = s if k == "placebo" else s ^ (2 >> a)
            pred = {key: answer(s) for key in COMPARE}
            pred.update(
                natural=answer(target),
                swap=answer(target),
                full=answer(s ^ 3),
                erase=answer(s ^ (2 >> a)),
            )
            rows.append({"kind": k, "state": s, "group": g, "axis": a, "pred": pred})
        result = diagnostic(rows)
        self.assertEqual(result["same"]["compose"]["expected"], 32)
        self.assertEqual(result["cross"]["pair_gaps"]["base"], [16, 16])
        self.assertEqual(
            result["erasure"]["precision"]["erase"],
            {"target": 0, "other": 16, "both": 0},
        )
        rows[0]["pred"]["base"] = [1, 1]
        d = diagnostic(rows)
        self.assertEqual(d["incompatible"]["base"], 1)
        self.assertEqual(d["same"]["compose"]["n"], 31)
        self.assertEqual(d["same"]["condition"]["read_error"], {"n": 1, "correct": 1})

    def test_shape(self):
        with self.assertRaises(ValueError):
            diagnostic([])
