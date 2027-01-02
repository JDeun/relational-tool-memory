import unittest

import rtm_repair_memodaydory_murre as m


def row(b, first=16):
    edit = m.Step(first, b, True)
    return {"edit": edit, "undo": m.Step(16, 0, False), "redo": edit}


class Replay(unittest.TestCase):
    def test_fallback(self):
        a = m.count([m.Step(2, 4, True), m.Step(16, 16, False), m.Step(16, 2, True)])
        self.assertEqual(a["generated"], 34)
        self.assertEqual(a["copied"], 14)
        for name in ("success", "failed_prefix", "no_certificate"):
            self.assertEqual(a[name], 1)

    def test_storage_and_steps(self):
        r = m.totals([(0, row(2))], "cdf")
        self.assertEqual(r["preparation"]["cache_bytes"], 490)
        self.assertEqual(r["preparation"]["random_bytes"], 128)
        self.assertEqual(m.prep(1, "gumbel")["random_bytes"], 4096)
        self.assertEqual(r["total"]["generated"], 4)
        self.assertEqual(r["all_steps"], 36)
        self.assertEqual(r["full_steps"], 80)

    def test_omit_all_rows_of_tool(self):
        r = m.omit([(0, row(1)), (1, row(2)), (0, row(4))])
        self.assertEqual(r["saved"]["edit"][:3], [14, 27, 41])
        self.assertEqual(r["saved"]["total"][0], 44)
        self.assertTrue(r["strict"]["edit"])
        self.assertFalse(m.omit([(0, row(1))])["strict"]["total"])

    def test_paired_cancellation(self):
        a = [(0, row(1)), (0, row(2))]
        r = m.compare(a, list(reversed(a)))
        self.assertEqual(r["edit"]["generated"], 2)
        self.assertEqual(r["undo"]["any"], 0)
        self.assertEqual(r["edit"]["matrix_minus_direct"], 0)

    def test_decode_rejects_inconsistencies(self):
        mock = {
            "first": [16] * m.SIZE,
            "b": [0] * m.SIZE,
            "changed": [False] * m.SIZE,
            "generated": 0,
            "success": m.SIZE,
            "max_abs": 0,
        }
        self.assertEqual(len(m.decode(mock)), m.SIZE)
        for key, bad in (
            ("first", [0] * m.SIZE),
            ("generated", 1),
            ("success", 0),
            ("max_abs", 1e-8),
        ):
            with self.assertRaises(ArithmeticError):
                m.decode({**mock, key: bad})
        with self.assertRaises(ValueError):
            m.decode({**mock, "changed": [True]})
        with self.assertRaises(ValueError):
            m.index({"cases": []})
