"""Small controlled tables with hand-computed smoothed contrasts."""

import unittest

import rtm_repair_memodaydory_cumin as cumin


class CuminTest(unittest.TestCase):
    def test_edit_and_retract(self):
        row = [-1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1]
        stats = cumin.count([row])
        expected = [[0] * 9 for _ in range(32)]
        expected[11] = [1, 1, 0, 1, 1, 0, 1, 1, 0]
        self.assertEqual(stats, expected)
        cumin.edit(stats, row, -1)
        self.assertEqual(stats, cumin.count([]))
        cumin.edit(stats, row, 1)
        self.assertEqual(stats, expected)

    def test_absolute_tie_and_reversal(self):
        rows = [
            [1, 1, 1, command, 1, 1, 1, u, 1, 1, -command * u, u]
            for command in (-1, 1)
            for u in (-1, 1)
        ]
        result = cumin.fit({"seed": 9, "rows": rows})
        self.assertEqual(result["seed"], 9)
        self.assertEqual(result["port"], 1)
        self.assertEqual(result["cause"], "forward")
        linked = result["effects"]["linked"]
        self.assertEqual(linked["normal"], ["0", "-1/8", "1/8"])
        self.assertEqual(linked["flipped"], ["0", "1/8", "1/8"])

    def test_unlinked_effects_do_not_select_the_port(self):
        rows = [
            [1, 1, 1, command, 1, -1, 1, u, 1, 1, 1, u]
            for command in (-1, 1)
            for u in (-1, 1)
        ]
        rows.extend([1, -1, -1, 1, 1, 1, 1, u, -1, -u, 1, 1] for u in (-1, 1))
        result = cumin.infer(cumin.count(rows))
        self.assertEqual((result["port"], result["cause"]), (2, "common"))
        unlinked = result["effects"]["unlinked"]
        self.assertEqual(unlinked["normal"], ["-1/8", "0", "0"])
        self.assertEqual(unlinked["flipped"], ["0", "0", "0"])

    def test_strata_have_equal_weight_even_with_missing_cells(self):
        rows = [[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]] * 3
        rows.append([-1, -1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1])
        result = cumin.infer(cumin.count(rows))
        # ((7/8 - 1/2) + (1/2 - 3/4) + 0 + 0) / 4
        self.assertEqual(result["effects"]["linked"]["normal"], ["1/32"] * 3)
        self.assertEqual((result["port"], result["cause"]), (0, "common"))
