import json
import unittest
from itertools import product

from rtm_preserve_observe import Observe
from rtm_preserve_world import new


def history(a=0, b=1):
    labels = (1, 3, 0, 2, 2, 0, 3, 1)
    bits = (a, 1, 0, 0, 1, 1, 1, b)
    return tuple(
        tuple(int(j == k) for j in range(4)) + (bit,)
        for k, bit in zip(labels, bits, strict=True)
    )


class ObserveTests(unittest.TestCase):
    def test_two_checks_identify_each_change(self):
        for a, b, mode in product((0, 1), (0, 1), ("noise", "local", "shared")):
            policy = Observe(history(a, b))
            expected = list(policy.belief)
            expected[0] ^= int(mode != "noise")
            expected[7] ^= int(mode == "shared")
            calls = []

            def check(tool, filename, expected=expected, calls=calls):
                self.assertEqual(filename, "verify.LOG")
                calls.append(tool)
                return expected[tool]

            result = policy.resolve(0, 1 - a, check, 2)
            self.assertEqual(result, json.loads(json.dumps(result)))
            self.assertEqual(result["peer"], 7)
            self.assertEqual(result["choice"], mode)
            self.assertEqual(result["belief"], expected)
            self.assertEqual(policy.belief, tuple(expected))
            self.assertEqual(calls, [0] if mode == "noise" else [0, 7])
            self.assertEqual(result["calls"], [[t, expected[t]] for t in calls])
            self.assertEqual(
                result["posterior"],
                [float(m == mode) for m in ("noise", "local", "shared")],
            )

    def test_budget_and_fractional_counts_change_query_order(self):
        policy = Observe(history())
        first = policy.resolve(0, 1, lambda t, f: 1, 1)
        self.assertEqual(first["calls"], [[0, 1]])
        self.assertEqual(first["prior"], [1, 1, 1])
        self.assertEqual(first["posterior"], [0, 0.5, 0.5])
        self.assertEqual(first["choice"], "local")
        self.assertEqual(policy.prior, [1, 1.5, 1.5])
        second = policy.resolve(1, 0, lambda t, f: 1, 1)
        self.assertEqual(second["calls"], [[6, 1]])
        self.assertEqual(second["prior"], [1, 1.5, 1.5])
        self.assertEqual(second["posterior"], [0.4, 0.6, 0])
        self.assertEqual(policy.prior, [1.4, 2.1, 1.5])
        self.assertEqual(first["prior"], [1, 1, 1])

    def test_shared_is_identified_by_first_peer_check(self):
        policy = Observe(history())
        policy.resolve(0, 1, lambda t, f: 1, 1)
        result = policy.resolve(1, 0, lambda t, f: 0, 2)
        self.assertEqual(result["calls"], [[6, 0]])
        self.assertEqual(result["choice"], "shared")
        self.assertEqual(policy.belief[6], 0)
        self.assertEqual(policy.belief[1], 0)

    def test_policy_uses_world_history(self):
        for family in ("linked", "noisy"):
            world = new(13, family)
            initial = world.history()
            policy = Observe(initial)
            self.assertEqual(policy.belief, tuple(row[4] for row in initial))
            for _ in range(4):
                anchor, reported = world.next_alert()
                result = policy.resolve(anchor, reported, world.check, 2)
                self.assertNotEqual(result["peer"], anchor)
                self.assertEqual(initial[result["peer"]][:4], initial[anchor][:4])
                self.assertEqual(world.used, len(result["calls"]))
                self.assertEqual(result["choice"], world.mode)
            self.assertEqual(sum(policy.prior), 7)

    def test_invalid_input_does_not_consume_a_check(self):
        policy = Observe(history())
        for anchor, reported, budget in (
            (0, 0, 2),
            (0, 2, 1),
            (-1, 1, 2),
            (8, 0, 1),
            (0, 1, 0),
            (0, 1, 3),
        ):
            with self.assertRaises(ValueError):
                policy.resolve(anchor, reported, self.fail, budget)
        with self.assertRaises(ValueError):
            Observe(history()[:-1])
        with self.assertRaises(ValueError):
            Observe(history()[:-1] + (history()[1],))
        with self.assertRaises(ValueError):
            Observe(((1, 1, 0, 0, 1),) + history()[1:])
