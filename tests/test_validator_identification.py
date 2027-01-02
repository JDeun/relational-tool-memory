import unittest

import validator_identification as mod


class TestPolicy(unittest.TestCase):
    def test_report(self):
        self.assertEqual(mod.candidates("0011"), (1, 2, 3))
        self.assertEqual(mod.candidates("1110"), (0,))
        self.assertRaises(ValueError, mod.predict, "1010", "adaptive", 1, None)

    def test_cost(self):
        def never(_):
            raise AssertionError("Zero budget")

        for policy in ("fixed", "per_report", "adaptive"):
            out = mod.predict("0011", policy, 0, never)
            self.assertEqual(out, {"prediction": "0110", "guess": 1, "checks": []})

    def test_unambiguous(self):
        self.assertEqual(mod.predict("1110", "adaptive", 2, None)["checks"], [])

    def test_hidden(self):
        visits = []

        def oracle(i):
            visits.append(i)
            return 1

        out = mod.predict("0011", "adaptive", 2, oracle)
        self.assertEqual(visits, [1])
        self.assertEqual(out["guess"], 1)

    def test_budgets(self):
        for rows in mod.GROUPS:
            for b in range(3):
                score, cost, _ = mod.adaptive(rows, b)
                self.assertLessEqual(-score, min(2**b, len(rows)))
                self.assertLessEqual(cost, b * len(rows))
