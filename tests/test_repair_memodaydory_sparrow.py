import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_sparrow as s


class SparrowTest(unittest.TestCase):
    def test_one_negative_calibration_product(self):
        like, p, post, mean, mode = s.posterior(1, 0)
        self.assertEqual(like["positive"], Q(1, 6))
        self.assertEqual(p, Q(5, 12))
        self.assertEqual(post["negative"], Q(1, 2))
        self.assertEqual(mean, Q(-1, 5))
        self.assertEqual(mode, "negative")

    def test_zero_tie_predicts_positive(self):
        self.assertEqual(s.pick([1] * 8), (1, 1, 1))
        self.assertEqual(s.stance(Q(0)), "ignore")

    def test_no_evidence(self):
        unit, data = s.tables(((0, 1, 2),) * 3)
        known = {e: tuple(map(s.pick, rows)) for e, rows in data.items()}
        r = s.summarize(1, unit, data, known)
        out = r["methods"]["mixture"]
        self.assertEqual(out["mean"], Q(1, 2))
        self.assertEqual(out["joint"], Q(7, 48))
        self.assertEqual(out["match_ignore"], 1)
        self.assertGreater(r["stance"]["reverse"], 0)

    def test_perfect_a_b_and_missing_c(self):
        unit, data = s.tables(((1, 1, 1), (1, 1, 1), (0, 1, 2)))
        oracle = tuple(map(s.pick, data["positive"]))
        ignore = tuple(map(s.pick, data["zero"]))
        x = s.metrics(data["positive"], unit, oracle, ignore)
        self.assertEqual(x["C"], Q(5, 6))
        self.assertEqual(x["mean"], Q(17, 18))
        self.assertEqual(x["joint"], Q(5, 6))
        self.assertEqual(x["match_ignore"], Q(1, 2))

    def test_cost_tie_prefers_fewer_tools(self):
        rows = [
            {
                "n": n,
                "methods": {"m": {"mean": Q(1, 2) + n * Q(1, 8), "joint": Q(0)}},
                "by_world": {},
            }
            for n in (0, 1)
        ]
        self.assertEqual(s.best(rows, "m", Q(1, 4), 2)["n"], 0)
        self.assertEqual(s.best(rows, "m", Q(1, 4), 4)["n"], 1)
