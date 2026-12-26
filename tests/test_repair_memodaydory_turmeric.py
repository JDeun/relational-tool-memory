"""TURMERIC checks on small hand-constructed training tables."""

import unittest
from itertools import product

import rtm_repair_memodaydory_turmeric as turmeric


def example(forward):
    # Aligned U reads X, whereas the linked port's unlinked role is Y.
    rows = []
    for x, y, link, command, error in product((-1, 1), repeat=5):
        u = -x * error if link == 1 else -x
        z = u * (command if forward else 1) if link == 1 else -y
        rows.append([x, y, link, command, -x * y, x, -y, u, link, x, z, x * y])
    return {"seed": 17, "repeats": 2, "rows": rows}


class TurmericTests(unittest.TestCase):
    def test_roles_and_linked_rates_use_the_ports_truth(self):
        model = turmeric.fit(example(True))
        self.assertEqual((model["port"], model["cause"]), (1, "forward"))
        self.assertEqual(model["roles"], [2, 0, 1, 0, 0, 1, 2])
        self.assertEqual(model["signs"], [-1, 1, -1, -1, 1, -1, 1])
        self.assertEqual(model["rates"], ["65/66"] * 3 + ["49/66"] + ["33/34"] * 3)
        self.assertEqual(model["marker"], "65/66")
        self.assertEqual(model["linked"], [["1/10", "9/10"], ["9/10", "1/10"]])
        self.assertEqual(sum(cell[0] for cell in model["stats"]), 32)

    def test_common_cause_pools_commands_before_smoothing(self):
        model = turmeric.fit(example(False))
        self.assertEqual((model["port"], model["cause"]), (1, "common"))
        self.assertEqual(model["linked"], [["1/18", "17/18"]] * 2)

    def test_zero_correlations_use_positive_sign_and_first_permutation(self):
        rows = [[*key, *([1] * 8)] for key in product((-1, 1), repeat=4)]
        model = turmeric.fit({"seed": 8, "repeats": 1, "rows": rows})
        self.assertEqual(model["roles"], [0, 1, 2, 0, 0, 0, 0])
        self.assertEqual(model["signs"], [1] * 7)
        self.assertEqual(model["rates"], ["1/2"] * 7)
        self.assertEqual(model["marker"], "1/2")

    def test_front_assignment_optimizes_the_three_roles_together(self):
        rows = []
        for x, y, link, command in product((-1, 1), repeat=4):
            a = x if link == 1 else y
            rows.append([x, y, link, command, a, x, x * y, y, link, x, y, x * y])
        model = turmeric.fit({"seed": 9, "repeats": 1, "rows": rows})
        self.assertEqual(model["roles"][:3], [1, 0, 2])
        self.assertEqual(model["rates"][:3], ["25/34", "33/34", "33/34"])
