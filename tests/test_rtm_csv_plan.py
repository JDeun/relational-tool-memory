import unittest

from rtm_csv_plan import act, fixed_plan, make_plan


def certain(pair):
    return [int(i == pair) for i in range(4)]


class CsvPlanTests(unittest.TestCase):
    def test_uniform_ties(self):
        table = [[0.25] * 4] * 16
        for budget in range(5):
            plan = make_plan(table, budget)
            self.assertEqual(plan["probes"], list(range(budget)))
            self.assertEqual(plan["choices"], [[0, 0]] * (1 << budget))
            self.assertEqual(plan["expected"], 0.25)

    def test_zero_budget_uses_joint_maximum_without_checks(self):
        # Both marginals prefer zero, but the most probable pair is 01.
        plan = make_plan([[0.29, 0.36, 0.35, 0]] * 16, 0)
        self.assertEqual(plan["expected"], 0.36)
        self.assertEqual(act(plan, self.fail), (0, 1))

    def test_subset_and_observed_bit_order(self):
        table = [certain(2 * (i & 1) + ((i >> 2) & 1)) for i in range(16)]
        one = make_plan(table, 1)
        self.assertEqual(
            one, {"probes": [1], "expected": 0.5, "choices": [[0, 0], [0, 1]]}
        )
        two = make_plan(table, 2)
        self.assertEqual(two["probes"], [1, 3])
        self.assertEqual(two["expected"], 1.0)
        self.assertEqual(two["choices"], [[0, 0], [1, 0], [0, 1], [1, 1]])
        calls = []

        def check(helper):
            calls.append(helper)
            return int(helper == 1)

        self.assertEqual(act(two, check), (0, 1))
        self.assertEqual(calls, [1, 3])
        self.assertEqual(make_plan(table, 3)["probes"], [0, 1, 3])

    def test_joint_dependence_and_full_observation(self):
        table = [certain(3 * (((i >> 3) ^ i) & 1)) for i in range(16)]
        self.assertEqual(make_plan(table, 1)["expected"], 0.5)
        self.assertEqual(make_plan(table, 2)["probes"], [0, 3])
        full = make_plan(table, 4)
        self.assertEqual(full["expected"], 1.0)
        self.assertEqual(full["choices"][8], [1, 1])
        self.assertEqual(full["choices"][9], [0, 0])

    def test_fixed_observations(self):
        table = [certain(2 * (i & 1) + ((i >> 2) & 1)) for i in range(16)]
        self.assertEqual(fixed_plan(table, []), make_plan(table, 0))
        self.assertEqual(fixed_plan(table, [1, 3]), make_plan(table, 2))
        reversed_plan = fixed_plan(table, [3, 1])
        self.assertEqual(reversed_plan["probes"], [3, 1])
        self.assertEqual(reversed_plan["choices"], [[0, 0], [0, 1], [1, 0], [1, 1]])
        self.assertEqual(act(reversed_plan, lambda i: int(i == 1)), (0, 1))
        self.assertEqual(fixed_plan(table, [0, 2])["expected"], 0.25)
        for bad in ([1, 1], [4], [-1], [1.5], [False], ["0"]):
            with self.assertRaises(ValueError):
                fixed_plan(table, bad)

    def test_table_and_budget_validation(self):
        ok = [certain(0)] * 16
        for budget in (-1, 2.0, True, 5):
            with self.assertRaises(ValueError):
                make_plan(ok, budget)
        with self.assertRaises(ValueError):
            make_plan(ok[:-1], 2)
        for bad in (
            [1, 0, 0],
            [0.2] * 4,
            [-0.1, 0.7, 0.4, 0],
            [0, 0, 0, float("nan")],
            [float("inf"), 0, 0, 0],
        ):
            with self.assertRaises(ValueError):
                make_plan([bad, *ok[1:]], 1)

    def test_bit_validation(self):
        plan = make_plan([certain(0)] * 16, 1)
        for value in (2, -1, "1", 0.5, None):
            with self.assertRaises(ValueError):
                act(plan, lambda _, value=value: value)
