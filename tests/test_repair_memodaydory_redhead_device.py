import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_redhead_device as d


class Panels(unittest.TestCase):
    def test_negation_keeps_direction_meaning(self):
        self.assertEqual(d.command(0, 0, 1, 0), "now steer the robot right")
        self.assertEqual(d.command(0, 0, 1, 1), "now do not steer the robot left")
        self.assertEqual(
            d.command(0, 0, 1, 1, "word"), "now do not steer the robot leftward"
        )
        self.assertEqual(
            d.command(0, 0, 1, 1, "order"), "do not steer the robot left now"
        )
        self.assertEqual(d.command(2, 1, 0, 1), "여기서 로봇을 오른쪽으로 보내지 마라")
        self.assertEqual(
            d.command(2, 1, 0, 1, "word"), "여기서 로봇을 우측으로 보내지 마라"
        )
        self.assertEqual(
            d.command(2, 1, 0, 1, "order"), "로봇을 여기서 오른쪽으로 보내지 마라"
        )

    def test_disjoint_tools_and_endings(self):
        for ko in (0, 1):
            self.assertEqual(len({pair[ko] for group in d.NAMES for pair in group}), 16)
            familiar, held = (
                {x for row in group[ko] for x in row} for group in d.ENDINGS
            )
            self.assertEqual(len(familiar), 16)
            self.assertEqual(len(held), 16)
            self.assertFalse(familiar & held)

    def test_one_factor_changes_at_a_time(self):
        self.assertEqual(d.PANELS, ("familiar", "word", "order", "ending"))
        # Fixed examples cover both word orders, languages and polarities.
        rows = [
            (0, 0, 1, 0, 0, 0, 1, 0),
            (1, 1, 0, 1, 1, 1, 0, 1),
            (6, 0, 0, 1, 2, 1, 1, 1),
            (7, 1, 1, 0, 3, 0, 0, 0),
        ]
        train = d.prompts_for(0, rows)
        val = d.prompts_for(1, rows)
        self.assertEqual((len(train), len(val)), (4, 16))
        for i, row in enumerate(rows):
            tool, ko, a, b, c, order, _, negative = row
            familiar, word, reordered, ending = [
                val[i + j * 4].split(" | ") for j in range(4)
            ]
            before = train[i].split(" | ")
            self.assertNotEqual(before[0], familiar[0])
            self.assertEqual(before[1:], familiar[1:])
            self.assertEqual(familiar[:3], ending[:3])
            self.assertNotEqual(familiar[3], ending[3])
            self.assertEqual(ending[3], d.ENDINGS[1][ko][tool % 4][c])
            for other in (word, reordered):
                self.assertEqual(other[0], familiar[0])
                self.assertEqual(other[3], familiar[3])
            for pos in (1, 2):
                which = order ^ (pos - 1)
                side = (a, b)[which] ^ negative
                self.assertEqual(familiar[pos][:2], "AB"[which] + " ")
                self.assertEqual(reordered[pos][:2], familiar[pos][:2])
                old = d.DIRECTIONS[0][ko][side]
                new = d.DIRECTIONS[1][ko][side]
                self.assertEqual(familiar[pos].count(old), 1)
                self.assertEqual(word[pos], familiar[pos].replace(old, new))
                self.assertNotEqual(familiar[pos], reordered[pos])
                self.assertCountEqual(familiar[pos].split(), reordered[pos].split())

    def test_training_boundary(self):
        row = (2, 0, 1, 0, 3, 0, 0, 0)
        for panel in ("word", "order", "ending"):
            with self.assertRaises(ValueError):
                d.render(0, *row, panel=panel)
        with self.assertRaises(ValueError):
            d.render(1, *row, panel="unknown")
        self.assertEqual(
            d.render(0, *row).split(" | ")[1:],
            d.render(1, 6, *row[1:]).split(" | ")[1:],
        )

    def test_identical_commands(self):
        for panel in d.PANELS:
            parts = d.render(1, 3, 1, 0, 0, 1, 0, 1, 1, panel=panel).split(" | ")
            self.assertEqual(parts[1][2:], parts[2][2:])


class Pairs(unittest.TestCase):
    def test_boundary_reflection(self):
        self.assertEqual([d.adjusted(n, -1) for n in (1, 6, 10, 15)], [2, 5, 9, 14])
        self.assertEqual([d.adjusted(n, 1) for n in (1, 6, 10, 15)], [2, 7, 11, 14])
        with self.assertRaises(ValueError):
            d.adjusted(6, 0)

    def test_separate_role_draws(self):
        def fake(key, domain, items):
            if domain.endswith("/step"):
                self.assertEqual(items, (-1, 1))
                return (1, -1) if domain.endswith("/1/step") else (-1, 1)
            return items

        with (
            patch.object(d.t, "_shuffle", side_effect=fake),
            patch.object(d.t, "_mask", return_value=[0, 1]) as mask,
        ):
            self.assertEqual(d.paired(None, 0, 1, 6), [[0, 0], [0, 1], [1, 1], [1, 0]])
            self.assertEqual(
                d.reference(None, 0, 1, 6), [[0, 0], [0, 1], [1, 1], [1, 0]]
            )
            args = [call.args for call in mask.call_args_list]
            self.assertEqual([x[2] for x in args], [5, 7, 6, 6])
            self.assertEqual(len({x[1] for x in args}), 4)

    def test_measurement_and_intervention(self):
        self.assertEqual(d.probes(1, 0, 0, [0, 1, 0, 1]), [0, 1, 1, 1])
        self.assertEqual(d.contrast(0, 1, 1, 0, 0), (1, [0, 0, 1]))
        self.assertEqual(d.contrast(0, 1, 3, 1, 1), (0, [0, 0, 0]))
