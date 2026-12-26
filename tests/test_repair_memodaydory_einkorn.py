import unittest

import rtm_repair_memodaydory_einkorn as e


class TestRecord(unittest.TestCase):
    def test_boundary(self):
        row = ("0" * 128, "2" * 128)
        self.assertEqual(e.counts(row), (128, 0))
        self.assertEqual(e.corrections(row), {(127, 0): 128, (128, 1): 128})

    def test_counts(self):
        pair = (128, 1)
        self.assertEqual(e.unpack(e.packet(pair))[1], pair)
        with self.assertRaises(ValueError):
            e.unpack((0, 0, 255))

    def test_change(self):
        start = ((1, (0, 1)), (2, (1, 3)))
        after = ((1, (0, 2)), (1, (1, 2)))
        self.assertEqual(e.changes(start, after), (1, 1, 1))

    def test_noncanonical(self):
        with self.assertRaises(ValueError):
            e.counts(("0" * 127, "0" * 128))
