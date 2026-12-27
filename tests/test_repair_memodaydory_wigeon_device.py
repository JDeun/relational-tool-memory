import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_wigeon_device as d


class Orders(unittest.TestCase):
    def test_meaningful_boundaries(self):
        self.assertEqual(d.command(0, 0, 1, 0), "Leave it open")
        self.assertEqual(d.command(0, 0, 1, 1), "Never leave it closed")
        self.assertEqual(d.command(1, 1, 0, 1), "열림 거절")
        self.assertEqual(d.command(0, 1, 0, 1, True), "열림은 허용 안 됨")
        self.assertEqual(d.command(0, 0, 1, 0, True), "The requested position is open")
        for block in d.ORDERS:
            for language in block:
                for yes, no in language:
                    for pattern in (yes, no):
                        self.assertEqual(pattern.count("{}"), 1)
                        self.assertGreaterEqual(len(pattern.split()), 2)
                        self.assertNotIn(pattern[-1], ".!?|")

    def test_disjoint_vocabulary(self):
        for ko in (0, 1):
            self.assertEqual(len({pair[ko] for group in d.NAMES for pair in group}), 16)
            for table in (d.ORDERS, d.ENDINGS):
                familiar, novel = (
                    {x for row in split[ko] for x in row} for split in table
                )
                self.assertFalse(familiar & novel)

    def test_same_event_and_order(self):
        # One English and one Korean hand example with opposite field order.
        rows = [(1, 0, 0, 1, 0, 1, 0, 0), (6, 1, 0, 1, 2, 0, 1, 1)]
        train = d.prompts_for(0, rows)
        validation = d.prompts_for(1, rows)
        self.assertEqual((len(train), len(validation)), (2, 4))
        for i, text in enumerate(train):
            old, seen, new = [
                s.split(" | ") for s in (text, validation[i], validation[2 + i])
            ]
            self.assertEqual([len(old), len(seen), len(new)], [4, 4, 4])
            self.assertNotEqual(old[0], seen[0])
            self.assertEqual(old[1:], seen[1:])
            self.assertEqual(seen[0], new[0])
            for j in (1, 2):
                self.assertEqual(seen[j][:2], new[j][:2])
                self.assertNotEqual(seen[j], new[j])
            self.assertNotEqual(seen[3], new[3])
        self.assertIn("Closed or open.", train[0].split(" | ")[0])
        self.assertIn("닫힘 또는 열림.", train[1].split(" | ")[0])
        self.assertEqual(train[0].split(" | ")[1], "B Make it open")
        self.assertEqual(train[1].split(" | ")[1], "A 열림 배제")
        self.assertEqual(
            validation[2].split(" | ")[2], "A The final state should be closed"
        )
        self.assertEqual(validation[3].split(" | ")[2], "B 닫힘 상태는 불가")
        with self.assertRaises(ValueError):
            d.render(0, *rows[0], unseen=True)

    def test_duplicate_commands(self):
        for unseen in (False, True):
            for ko in (0, 1):
                fields = d.render(1, 3, ko, 0, 0, 1, 0, 1, 1, unseen=unseen).split(
                    " | "
                )
                self.assertEqual(fields[1][2:], fields[2][2:])
                self.assertIn(d.STATES[ko][1], fields[1])
                self.assertNotIn(d.STATES[ko][0], fields[1])

    def test_wording_by_remainder(self):
        low = d.render(0, 2, 0, 1, 0, 3, 0, 0, 0)
        high = d.render(1, 6, 0, 1, 0, 3, 0, 0, 0)
        self.assertEqual(low.split(" | ")[1:], high.split(" | ")[1:])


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
