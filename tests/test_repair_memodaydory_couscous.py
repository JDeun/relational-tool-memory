import unittest

import rtm_repair_memodaydory_couscous as c


class TestReopen(unittest.TestCase):
    def test_reopened(self):
        row = c.audit([[0, 0], [0, 1]], "role")
        self.assertEqual(row["counts"]["reopen"], 1)
        self.assertEqual(row["example"]["completions"], [[1, 0, 0], [1, 1, 1]])

    def test_fully_observed(self):
        row = c.audit([[0, 1], [1, 0]], "wire")
        self.assertEqual(row["counts"]["changed"], 8)
        self.assertEqual(row["counts"]["reopen"], 0)

    def test_constant(self):
        self.assertEqual(c.audit([[0, 0], [0, 0]], "wire")["counts"]["edits"], 0)
