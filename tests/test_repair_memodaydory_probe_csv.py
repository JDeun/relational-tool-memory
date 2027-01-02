"""Selected literal CSV examples only."""

import unittest

from rtm_repair_memodaydory_probe_csv import accepts, make_record, trial


class ProbeCSV(unittest.TestCase):
    def test_literals(self):
        self.assertEqual(make_record(0), "id,qty\na,17\n")
        self.assertEqual(make_record(3), "ID;QTY\na;17\n")
        self.assertEqual(make_record(28), 'id,qty\na," +17"\n')
        self.assertEqual(make_record(31), 'ID;QTY\na;" +17"\n')

    def test_enabled_options_are_optional(self):
        self.assertEqual(trial(0, 0), 1)
        self.assertEqual(trial(31, 0), 1)
        self.assertEqual(trial(7, 3), 1)
        self.assertEqual(accepts(31, 'ID;QTY\r\na;" +17"\r\n'), 1)
        self.assertEqual(accepts(29, 'id,qty\na," +17"'), 1)
        self.assertIs(type(trial(2, 1)), int)

    def test_unsupported_conventions(self):
        self.assertEqual(accepts(2, "ID;QTY\na;17"), 0)
        self.assertEqual(accepts(1, "ID;QTY\na;17"), 0)
        self.assertEqual(accepts(24, 'id,qty\na," +17"'), 0)
        self.assertEqual(accepts(20, 'id,qty\na," +17"'), 0)
        self.assertEqual(accepts(12, 'id,qty\na," +17"'), 0)

    def test_schema_values_and_bad_masks(self):
        for bad in (
            "",
            "qty,id\na,17",
            "id,qty\na,18",
            "id,qty\nb,17",
            "id,qty\na,017",
            "id,qty\na,17,b",
            "id,qty\na,17\na,17",
            'id,qty\na,"17',
        ):
            self.assertEqual(accepts(31, bad), 0)
        for mask in (-1, 32, True, 1.0, None):
            with self.assertRaises(ValueError):
                make_record(mask)
            with self.assertRaises(ValueError):
                accepts(mask, "id,qty\na,17")
