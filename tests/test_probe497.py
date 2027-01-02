import unittest
from itertools import product

from rtm_active497 import direct
from rtm_probe497 import decide, filter_history, ledger, matrix, prior, run_policy


class ProbeTest(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(prior(0, 3), (81, 81, 81, 81))
        self.assertEqual(
            sum(sum(prior(a, b)) for a, b in product(range(4), repeat=2)), 40000
        )
        self.assertEqual(prior(0, 0), (6561, 81, 81, 1))

    def test_plan(self):
        for t in ["csv", "shlex"]:
            m = matrix(t)
            self.assertEqual(
                m, ((0, 0, 0, 0), (3, 2, 3, 2), (3, 3, 2, 2), (6, 5, 4, 3))
            )
            self.assertEqual(len(set(ledger(t))), 4)
            for i, signs in enumerate(["0000", "0101", "0011", "0110"]):
                self.assertEqual(decide(prior(0, 3), m, [v == "1" for v in signs]), i)

    def test_withdraw(self):
        w = prior(1, 2)
        m = matrix("csv")
        one = [("a", 1, 2)]
        self.assertEqual(filter_history(w, m, one * 3), (0, 81, 0, 81))
        with self.assertRaises(ValueError):
            filter_history(w, m, one + [("a", 1, 3)])

    def test_blind(self):
        q = 'csv 2\n"1,2",3\nA. No B. Yes\n?'
        self.assertEqual(direct(q), [1, -1, 1, -1])
        rows = run_policy("csv", direct(q))
        self.assertEqual(len(rows), 64)
        self.assertEqual(rows[4][:4], [1, 3, 1, 1])
        self.assertEqual(rows[5][:4], [1, 2, 1, 0])
