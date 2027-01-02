import unittest

import rtm_repair_memopick_choice as p


class Precommit(unittest.TestCase):
    def test_no_peek(self):
        def one(a, b):
            if (a, b) in [(9, 8), (7, 2)]:
                raise AssertionError("Probe executed too soon")
            return a + b

        pair = [
            (
                "x",
                ("sum", "product"),
                (one, lambda a, b: a * b),
                (2, 2),
                (9, 8),
                (7, 2),
                (4, 3),
                None,
            )
        ]
        plans = p.schedule(pair)[0]
        self.assertEqual(plans[0], plans[1])
        self.assertEqual(plans[0]["choice"], 0)

    def test_ambiguous(self):
        a = p.decide(("(2, 2)", "4"), ("(2, 2)", "(8, 10)"), ("(7, 8)", "15", "56"))
        self.assertEqual(a["choice"], -1)
        self.assertEqual(a["value"], ["0", "1/2"])
        b = p.decide(a["observed"], a["probes"], ("(7, 8)", "56", "15"))
        self.assertEqual(a["choice"], b["choice"])
