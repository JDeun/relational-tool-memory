import unittest

from rtm_bridge_verify import (
    contrasts,
    correct,
    diagnose,
    dominates,
    get,
    outcome,
    summarize,
)


def log(one, two):
    d = {}
    for key in ["first", "two", "natural"]:
        p = one if key == "first" else two
        d[key] = {m: p for m in ("early", "late", "output", "context")}
        d[key]["base"] = [p[0]]
        if key != "first":
            d[key]["direct"] = two
    return {"scores": d}


A = [3, 2, 1, 3, 2, 20]
B = [1, 2, 0, 2, 1, 21]
OLD = [A, A]
OK = [A, B]
BAD = [B, A]


class Verified(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(correct([[1, 1, 0], [0, 1, 1]]), [False, True])
        self.assertEqual(correct([[1, 1, 0], [0, 1, 1]], True), [False, False])

    def test_anti(self):
        self.assertEqual(get(log(OLD, OK), "two", "reversed"), BAD)
        self.assertEqual(get(log(OK, OK), "first", "base"), OLD)

    def test_conditional(self):
        data = [log(OLD, OK), log(BAD, OK), log(OK, OLD)]
        diag = diagnose(data)["early"]
        self.assertEqual(diag["two_without_first"], 2)
        self.assertEqual(diag["wrong_first_right_endpoints"], 3)
        self.assertEqual(diag["first_without_two"], 1)

    def test_retrieval(self):
        self.assertEqual(
            outcome(log(BAD, OK), "direct", ["first", "two"]), [True, True]
        )
        self.assertEqual(
            outcome(log(BAD, OK), "early", ["first", "two"]), [False, False]
        )
        self.assertEqual(summarize([log(BAD, OK)], "direct", ["first"])["both"], 1)

    def test_bounds(self):
        d = summarize(
            [log(OK, OK), log(OLD, OK), log(OK, BAD)], "early", ["first", "two"]
        )
        self.assertEqual(d["both"], 1)
        self.assertEqual(d["pair_bias"]["directional"], 1)
        self.assertEqual(d["top_both"], 1)

    def test_exclusion(self):
        a = log(OK, OK)

        def summary(rows):
            return {"reversed": {"two": contrasts(rows, ["two"], "reversed")}}

        self.assertFalse(dominates(summary([a]), ["two"]))
        self.assertTrue(dominates(summary([a, a]), ["two"]))
        self.assertFalse(dominates(summary([a, a, log(OK, BAD)]), ["two"]))
