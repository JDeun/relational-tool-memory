"""Small artificial checks for the independent tie and storage audit."""

import unittest

import rtm_repair_memodaydory_civet as c


class IntegerAudit(unittest.TestCase):
    def test_position_likelihood(self):
        # (+,-) has two possible sources, with signals (3,-5,-7,4) and (7,-7,-5,-4).
        self.assertEqual(
            c.likelihood((1, -1), (1, 1, -1, -1)), 11 * 3 * 15 * 4 + 15 * 1 * 13 * 12
        )

    def test_uniform_votes(self):
        scores = c.votes([[0] * 4] * 16)
        self.assertEqual(scores[0].count(0), 6)
        self.assertEqual(scores[0][0], -4)
        result = c.storage(scores)
        self.assertEqual(result["bits"], 1)
        self.assertEqual(result["classes"], 2)
        self.assertEqual(result["fixed_bits"], [1] * 16)

    def test_correction_classes(self):
        inputs = [[int(i % 4 == k) * 10 for k in range(4)] for i in range(16)]
        result = c.storage(c.votes(inputs))
        self.assertEqual(result["classes"], 16)
        self.assertEqual(result["bits"], 4)
        self.assertEqual(result["members"]["0" * 16], [0])
        self.assertEqual(result["members"]["1" * 16], [15])

    def test_tie_split(self):
        rows = [("0", True, (1, 3)), ("1", False, (5, 1))]
        plan = dict.fromkeys(c.METHODS, "01")
        plan.update(bf16="11", flags="10")
        result = c.summarize(rows, [plan])
        self.assertEqual(result["tie"]["disagreements"]["bf16"], 1)
        self.assertEqual(result["non_tie"]["fallback"], 0)
        self.assertEqual(result["all"]["fallback_rate"], "1/2")
        self.assertEqual(result["all"]["weighted_fallback_rate"], "2/5")
        self.assertEqual(result["all"]["accuracy"]["checked"], "1/5")

    def test_inconsistent_fallback(self):
        plan = dict.fromkeys(c.METHODS, "0" * c.ROWS)
        plan.update(flags="1" * c.ROWS, slot="1" * c.ROWS)
        with self.assertRaises(ArithmeticError):
            c.verify(plan)
