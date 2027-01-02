"""MARBLE hand checks for swapping post-token memory without replacing a reply."""

import unittest

import rtm_repair_memodaydory_marble as m
import torch


def trace(value):
    tail = torch.full((1, 3, 2), value)
    state = torch.full((1, 4, 3, 2), value)
    cache = m.s.cache.Cache(tail, state)
    hidden = torch.full((1, 8), value)
    return m.Trace(cache, cache, hidden, hidden)


class TestMarble(unittest.TestCase):
    def setUp(self):
        self.clean = trace(0.0)
        self.written = trace(1.0)

    def test_keep(self):
        self.assertIs(m.restore("keep", self.written, self.clean), self.written)

    def test_early(self):
        row = m.restore("early", self.written, self.clean)
        self.assertIs(row.early, self.clean.early)
        self.assertIs(row.late, self.written.late)

    def test_matrices(self):
        row = m.restore("matrices", self.written, self.clean)
        report = m.compare(row, self.clean)
        self.assertEqual(report["state0"]["rows"], 0)
        self.assertEqual(report["state2"]["rows"], 0)
        self.assertEqual(report["tail2"]["rows"], 1)
        self.assertEqual(report["tail0"]["rows"], 1)

    def test_full(self):
        row = m.restore("full", self.written, self.clean)
        self.assertIs(row.early, self.clean.early)
        self.assertIs(row.late, self.clean.late)
        self.assertIs(row.h3, self.written.h3)
        self.assertIs(row.h1, self.written.h1)

    def test_mismatch(self):
        with self.assertRaises(ArithmeticError):
            m.verify(self.clean, self.written)
