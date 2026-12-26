import unittest
from collections import Counter
from unittest.mock import call, patch

import rtm_repair_memodaydory_acorn as acorn


class AcornTests(unittest.TestCase):
    def test_balanced_reproducible_assignments(self):
        devices = ((0, 1, 1), (1, 0, 0))
        with patch.object(acorn.a, "HYPS", devices):
            hidden = acorn.assignments()
            self.assertEqual(hidden, acorn.assignments())
        self.assertEqual(Counter(hidden), {h: 4 for h in devices})

    def test_response_boundary_and_public_fields(self):
        setting = (1, -1, 1, -1)
        with (
            patch.object(acorn.a, "CONTROL", (setting,)),
            patch.object(acorn, "Random") as random,
        ):
            rng = random.return_value
            rng.randrange.side_effect = [0, 26, 27]
            result = acorn.record(7, (0, 0, 0))
        random.assert_called_once_with(1772108)
        self.assertEqual(rng.randrange.call_args_list, [call(32)] * 3)
        expected = [[*setting, d] for d in (1, 1, -1)]
        rng.shuffle.assert_called_once_with(expected)
        self.assertEqual(result, {"id": 7, "rows": expected})

    def test_record_streams_do_not_depend_on_generation_order(self):
        controls = ((-1, 1, 1, -1), (1, -1, -1, 1))
        with patch.object(acorn.a, "CONTROL", controls):
            first = acorn.record(1, (1, 0, 0))
            acorn.record(0, (1, 0, 0))
            self.assertEqual(first, acorn.record(1, (1, 0, 0)))
        rows = first["rows"]
        self.assertEqual(
            Counter(tuple(row[:4]) for row in rows), {s: 3 for s in controls}
        )
        self.assertTrue(all(len(row) == 5 and row[-1] in (-1, 1) for row in rows))
