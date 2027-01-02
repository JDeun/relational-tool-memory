import json
import unittest
from itertools import combinations, product

from rtm_induce_ceiling import analyze

HISTORY = ((), (0,), (-1, 2))
PROBES = (3, 4, 5, 6, 7)
A = ((), (2,))
B = ((), (3,))
C = ((1,), (3,))


def case(bits, pair):
    return HISTORY + tuple((int(bit),) for bit in bits) + pair


ROWS = (
    case("00000", A),
    case("01100", A),
    case("10000", B),
    case("10100", B),
    case("10000", C),
)


def evaluate(rows, truth, probes=PROBES):
    return analyze(rows, HISTORY, probes, truth[-2:], tuple(truth[i] for i in probes))


class CeilingTests(unittest.TestCase):
    def test_truth_specific_success_does_not_guarantee_identification(self):
        first = evaluate(ROWS, ROWS[0])
        self.assertEqual(
            first,
            {
                "count": 5,
                "pairs": 3,
                "guaranteed": [],
                "before": 2 / 5,
                "after": 4 / 5,
                "residual": [1, 3, 3, 3, 3],
            },
        )
        other = evaluate(ROWS, ROWS[-1])
        self.assertEqual(other.pop("residual"), [2, 3, 3, 3, 3])
        first.pop("residual")
        self.assertEqual(other, first)

    def test_probe_order_and_matching_history(self):
        rows = (ROWS[0], ROWS[1], ROWS[2])
        extra = ((99,),) + ROWS[4][1:]
        result = evaluate([*rows, rows[0], extra], rows[1], (6, 7, 5, 3, 4))
        self.assertEqual(result["guaranteed"], [3])
        self.assertEqual(result["residual"], [2, 2, 1, 1, 1])
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["before"], 2 / 3)
        self.assertEqual(result["after"], 1.0)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_brute_force_decisions_across_all_nonempty_subsets(self):
        # Independently try every constant prior guess and every deterministic
        # two-reply decision rule instead of forming response partitions.
        rows = ROWS + (case("01011", C),)
        for n in range(1, len(rows) + 1):
            for sample in combinations(rows, n):
                result = evaluate(sample, sample[0])
                pairs = {r[-2:] for r in sample}
                before = max(sum(r[-2:] == p for r in sample) for p in pairs)
                best = {
                    i: max(
                        sum(rule[r[i][0]] == r[-2:] for r in sample)
                        for rule in product(pairs, repeat=2)
                    )
                    for i in PROBES
                }
                self.assertEqual(result["before"], before / n)
                self.assertEqual(result["after"], max(best.values()) / n)
                self.assertEqual(
                    result["guaranteed"], [i for i in PROBES if best[i] == n]
                )

    def test_invalid_evidence(self):
        for probes in ((3, 4, 5, 6, 6), (3, 4, 5, 6, 8), (2, 4, 5, 6, 7)):
            with self.assertRaises(ValueError):
                evaluate(ROWS, ROWS[0], probes)
        for rows in ((), (ROWS[0][:-1],), (ROWS[2],)):
            with self.assertRaises(ValueError):
                evaluate(rows, ROWS[0])
        with self.assertRaises(ValueError):
            analyze(ROWS, HISTORY, PROBES, A, ROWS[2][3:8])
