import random
import unittest

from rtm_induce_lang import program
from rtm_induce_net import init
from rtm_induce_search import Bank, solve
from rtm_induce_tasks import PROBES, Tool, inputs


class SearchTests(unittest.TestCase):
    def test_duplicate_charged(self):
        bank = Bank((((1, 2), (3, 4)),))
        bank.execute((), 1)
        self.assertEqual(len(bank.attempts), 1)
        self.assertEqual(bank.level(1), [])
        with self.assertRaises(AssertionError):
            bank.execute((), 1)

    def test_shorter_reopens(self):
        bank = Bank((((2, 4), (9, 15)),))
        bank.execute((), 5)
        bank.execute((5,), 6)
        bank.execute((5, 6), 4)
        self.assertEqual(bank.shortest[((-6, -10),)], (5, 6, 4))
        bank.execute((5,), 10)
        self.assertNotIn((5, 6, 4), bank.values)
        self.assertEqual(bank.shortest[((-6, -10),)], (5, 10))
        bank.execute((5, 10), 5)
        self.assertIn((5, 10, 5), bank.values)
        self.assertEqual(len(bank.attempts), 5)

    def test_controlled(self):
        models = init(889)
        rows = inputs(random.Random(102))
        code = (4, 1, 5)
        hist = tuple(program(code, r) for r in rows[:3])
        call = lambda mode: solve(models, rows, hist, Tool(code, rows), mode)
        d = call("memory")
        self.assertEqual(d, call("external"))
        self.assertIn(d["check"][0], PROBES)
        self.assertEqual(d["cuts"], [12, 24, 36, 54, 84])
        self.assertEqual(len(set(d["attempts"])), 84)
        self.assertIsNone(call("no_check")["check"])
        self.assertEqual(call("direct")["attempts"], call("late")["attempts"])
