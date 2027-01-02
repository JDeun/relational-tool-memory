import unittest

import rtm_repair_memodaydory_saddleback as s


class TestSaddleback(unittest.TestCase):
    def test_paired_replicates(self):
        rows = [
            {"write_gate": [4, 1], "raw": [1, 0]},
            {"write_gate": [4, 2], "raw": [4, 0]},
            {"write_gate": [0, 3], "raw": [6, 0]},
        ]
        samples = [(0, 0, 0), (0, 1, 2), (1, 1, 1), (2, 2, 2)]
        report = s.paired(rows, "raw", samples)
        self.assertEqual(report["deltas"], [3, 0, -6])
        self.assertEqual(report["mean"], -1)
        self.assertEqual(report["interval95"], [-6, 3])
        self.assertEqual(
            [report[k] for k in ("positive", "tie", "negative")], [1, 1, 1]
        )
        self.assertEqual(s.paired(rows, "write_gate", samples)["interval95"], [0, 0])

    def test_percentile_ranks(self):
        rows = [{"write_gate": [n, 0], "raw": [0, 0]} for n in range(2)]
        samples = [(0, 0)] + [(0, 1)] * 38 + [(1, 1)]
        self.assertEqual(s.paired(rows, "raw", samples)["interval95"], [0, 0.5])

    def test_private_random_stream(self):
        self.assertEqual(s.draws(3, 5, 7), s.draws(3, 5, 7))
        self.assertEqual(s.draws(1, 2, 7), [(0,), (0,)])
