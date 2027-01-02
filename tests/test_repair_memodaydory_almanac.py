"""Hand-built permission trees, independent of the experiment histories."""

import unittest
from fractions import Fraction

import rtm_repair_memodaydory_almanac as al
import rtm_repair_memodaydory_sundial as su


def stops(a, b, depth):
    unit = su.FUTURE_DEN // 8
    return [
        (su.stop((a * unit, 0, b * unit, 0), "F", answer, depth),) * 3
        for answer in (0, 1)
    ]


def toy():
    # Z teaches nothing immediately but enables a perfect second check.
    # E yields 3/4 accuracy and no possible further improvement.
    perfect = ((stops(2, 0, 2), ()), (stops(0, 2, 2), ()))
    z = (stops(2, 2, 1), (perfect,))
    e = ((stops(3, 1, 1), ()), (stops(1, 3, 1), ()))
    return stops(4, 4, 0), ((z, z), e)


def results(q):
    scores = al.policies(al.options(toy(), al.ZERO), q)
    return {
        name: al.summarize(row, su.FUTURE_DEN * q.denominator)
        for name, row in scores.items()
    }


class AlmanacTest(unittest.TestCase):
    def test_only_first_action_is_frozen(self):
        rows = results(Fraction(1, 2))
        # Equal hit rates favor E, which needs only one check.
        self.assertEqual(rows["full"], rows["first0"])
        self.assertEqual(rows["full"]["first"]["E"], "1")
        self.assertEqual(rows["full"]["net"], "95/128")
        self.assertEqual(
            rows["first1"],
            {
                "H": "3/4",
                "J": "3/4",
                "checks": "3/2",
                "net": "189/256",
                "first": {"stop": "0", "Z": "1", "E": "0"},
            },
        )

    def test_announcement_precedes_first_choice(self):
        rows = results(Fraction(3, 4))
        self.assertEqual(rows["full"], rows["first1"])
        self.assertEqual(rows["full"]["H"], "7/8")
        self.assertEqual(rows["full"]["checks"], "7/4")
        self.assertEqual(rows["announced"]["H"], "15/16")
        self.assertEqual(rows["announced"]["checks"], "7/4")
        self.assertEqual(
            rows["announced"]["first"], {"stop": "0", "Z": "3/4", "E": "1/4"}
        )

    def test_denial_is_free(self):
        rows = results(Fraction(0))
        self.assertEqual(rows["first1"]["H"], "1/2")
        self.assertEqual(rows["first1"]["checks"], "1")
        self.assertEqual(rows["first1"]["net"], "63/128")
        self.assertEqual(rows["announced"], rows["full"])

    def test_action_ties(self):
        lo, hi = (0, 0, 0, 1), (0, 0, 0, 2)
        self.assertEqual(al.choose([hi, hi, hi]), 0)
        self.assertEqual(al.choose([lo, hi, hi]), 1)

    def test_answer_tie_under_zero_scored_under_true_law(self):
        # F is 0, fair, or 1 as sigma rises. The zero policy breaks
        # the root answer tie toward 0, which always loses at sigma=1.
        answers, branches = toy()
        for i in (0, 1):
            answers[i] = tuple(stops(8 - b, b, 0)[i][0] for b in (0, 4, 8))
        truth = (0, 0, 1)
        fixed = al.options((answers, branches), al.ZERO, truth)
        optimal = al.options((answers, branches), truth)
        self.assertEqual(fixed[0][0][1], 0)
        self.assertEqual(optimal[0][0][1], su.FUTURE_DEN)


if __name__ == "__main__":
    unittest.main()
