import unittest

from rtm_repair_memodaydory_triple_csv import accepts, trial


class TripleCSVTest(unittest.TestCase):
    def test_single_conventions_and_supersets(self):
        self.assertEqual(trial(1, 1), 1)
        self.assertEqual(trial(1, 2), 1)
        self.assertEqual(trial(1, 3), 0)
        self.assertEqual(trial(1, 31), 0)
        self.assertEqual(trial(0, 31), 1)

    def test_space_sign_and_quotes(self):
        self.assertEqual(accepts(1 << 9, 'id,qty\na,"+17"\n'), 0)
        self.assertEqual(accepts(1 << 9, 'id,qty\na," 17"\n'), 1)
        self.assertEqual(accepts(1 << 7, 'id,qty\na," +17"\n'), 0)
        self.assertEqual(accepts(1 << 7, "id,qty\na,+17"), 1)

    def test_multiple_faults(self):
        faults = (1 << 6) | (1 << 1)
        self.assertEqual(accepts(faults, 'ID;QTY\r\na;"17"\r\n'), 0)
        self.assertEqual(accepts(faults, "id;qty\na; 17\n"), 0)
        self.assertEqual(accepts(faults, 'ID;QTY\n"a";17\n'), 1)

    def test_reader_still_checks_schema_and_data(self):
        self.assertEqual(accepts(0, "id,count\na,17\n"), 0)
        self.assertEqual(accepts(0, "id,qty\na,18\n"), 0)
        self.assertEqual(accepts(0, 'id,qty\na,"17\n'), 0)
        self.assertEqual(accepts(1023, "id,qty\na,17\n"), 1)

    def test_invalid_masks(self):
        for faults in (-1, 1024, True, 1.5, None):
            with self.subTest(faults=faults), self.assertRaises(ValueError):
                trial(faults, 0)
        with self.assertRaises(ValueError):
            trial(0, 32)
