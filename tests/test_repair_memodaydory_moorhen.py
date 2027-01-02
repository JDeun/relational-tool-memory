import unittest

import rtm_repair_memodaydory_moorhen as m


class MoorhenTests(unittest.TestCase):
    def test_endpoint_and_half(self):
        self.assertEqual(m.decide(2, 7, 8, 4, 0, "A"), (0, 0, None))
        self.assertEqual(m.decide(2, 0, 0, 8, 5, "B"), (1, 0, None))
        self.assertEqual(m.decide(4, 0, 8, 0, 8, "A"), (0, 1, None))
        self.assertEqual(m.decide(4, 8, 0, 0, 8, "A"), (0, 2, None))

    def test_decreasing_endpoint(self):
        self.assertEqual(m.decide(4, 8, 0, 8, 0, "A"), (0, 1, None))
        self.assertEqual(m.decide(4, 8, 0, 8, 0, "B"), (0, 2, None))
        self.assertEqual(m.decide(7, 0, 1, 8, 0, "B"), (1, 1, None))

    def test_seven_eighths_does_not_certify(self):
        for q, a, b, first in [(1, 4, 8, "A"), (7, 8, 4, "B")]:
            self.assertEqual(m.decide(q, a, b, 0, 8, first, 7), (0, 1, 256))
            self.assertEqual(m.decide(q, a, b, 0, 8, first, 8), (1, 2, None))

    def test_three_quarters_truth_tie(self):
        self.assertEqual(m.score(2, 5, 1, 0, 8), 256)
        self.assertEqual(m.decide(2, 5, 1, 0, 8, "A", 6), (1, 1, 304))
        self.assertEqual(m.decide(2, 5, 1, 0, 8, "A", 7), (0, 2, None))

    def test_one_certain_source(self):
        examples = {}
        row = m.panel(0, 0, 8, examples)
        total = m.counters()
        m.merge(total, row)
        self.assertEqual(total, row)
        self.assertEqual(row["ties"], 9)
        self.assertEqual(row["orders"]["A"]["reads"], 81)
        self.assertEqual(row["orders"]["B"]["reads"], 162)
        self.assertEqual(row["orders"]["likely"]["histogram"], [0, 81, 0])
        self.assertEqual(row["forced"]["always"]["saved_reads"], 0)
        self.assertEqual(examples, {})


if __name__ == "__main__":
    unittest.main()
