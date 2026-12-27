import json
import unittest
from fractions import Fraction as F

import rtm_repair_memodaydory_boxfish as b


class BoxfishTest(unittest.TestCase):
    def test_ties_and_strict_probe_threshold(self):
        table = ((F(7, 32), F(1, 32)), (F(1, 32), F(7, 32)))
        stop = b.choose(table, F(3, 8))
        self.assertEqual(stop, b.Decision(False, 1, (1, 1), F(1, 2), F(1, 4), F(1, 4)))
        buy = b.choose(table, F(1, 3))
        self.assertTrue(buy.ask)
        self.assertEqual(buy.answers, (0, 1))
        self.assertEqual(buy.hits, F(7, 16))

    def test_hidden_input_is_pooled_before_choosing(self):
        # An off-grid example. Given first=0, Pr(t=1)=5/8. With A positive
        # and B unknown, the probability of a positive answer is 11/16.
        d, fee = F(1, 3), F(1, 10)
        tables = b.cells(d, 0, b.A)
        self.assertEqual(len(tables), 4)
        row = b.choose(tables[1, 1], fee)
        self.assertEqual(row.mass, F(1, 8))
        self.assertFalse(row.ask)
        self.assertEqual(row.hits, F(11, 128))
        b.check_cell(d, 0, 1, b.A, 1, row, fee)
        self.assertEqual(
            b.score(d, 0, b.A, tables, fee), b.Value(F(13, 32), 0, F(13, 32), F(13, 32))
        )

    def test_different_encoders_by_report_and_tie_resolution(self):
        high = b.Value(F(3, 8), F(0), F(3, 8), F(3, 8))
        low = b.Value(F(1, 4), F(0), F(1, 4), F(1, 4))
        tied = b.Value(F(2, 5), F(1, 4), F(3, 8), F(1, 4))
        scores = {(0, b.A): high, (0, b.B): tied, (1, b.A): low, (1, b.B): high}
        value, info = b.best(scores, [(b.B, b.B), (b.A, b.B), (b.A, b.A)])
        self.assertEqual(value.net, F(3, 4))
        self.assertEqual(info["encoder_by_report"], ["0011", "0101"])
        self.assertEqual(info["net_optima"], 2)
        self.assertEqual(info["max_checks_among_optima"], "1/4")
        json.dumps(info, allow_nan=False)

    def test_hidden_wiring_does_not_determine_unobserved_signs(self):
        d, fee = F(2, 5), F(1, 7)
        constant = (0, 0, 0, 0)
        table = b.cells(d, 1, constant)
        self.assertEqual(len(table), 2)
        self.assertEqual(
            b.score(d, 1, constant, table, fee), b.Value(F(1, 4), 0, F(1, 4), F(1, 4))
        )


if __name__ == "__main__":
    unittest.main()
