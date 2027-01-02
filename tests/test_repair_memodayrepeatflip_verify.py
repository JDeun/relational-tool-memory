"""Synthetic replay of cached room and platform contrasts on fresh streams."""

import unittest
from types import SimpleNamespace

import numpy as np
import rtm_repair_memodayrepeatflip_verify as verify


def study(base, key):
    future = np.tile([6, 2], (64, 4, 1))
    scores = np.zeros((64, 9, 4, 8), dtype=np.float32)
    scores[..., 7] = 100  # Unavailable number.
    scores[:, 0, :, 6] = 2
    scores[:, 1, :, 6] = scores[:, 2, :, 2] = 2
    scores[:, 3, :, 2] = scores[:, 4, :, 6] = 2
    native = np.full((2, 64, 9, 4), 2, dtype=np.int64)
    native[:, :, [0, 1, 4]] = 6
    lock = {key: native, "contrast": native[:, :, 1:3].copy()}
    records = {
        base: {"future": future},
        base + 2: {"scores": scores},
        base + 3: {"scores": scores.copy()},
        base + 4: lock,
    }
    return SimpleNamespace(read=records.__getitem__)


class RepeatFlipTest(unittest.TestCase):
    def test_tasks_are_paired_and_blank_ties_go_low(self):
        for base, key in ((8813, "pred"), (8826, "native")):
            fixture = study(base, key)
            values = verify.reader_tables(fixture, base, key)
            self.assertEqual(values.shape, (2, 3, 4, 64))
            np.testing.assert_array_equal(values[0, 0, :, 0], [4, 0, 0, 4])
            np.testing.assert_array_equal(values[0, 1, :, 0], [0, 4, 4, 0])
            # Blank native logits favor the larger number. The difference is zero.
            np.testing.assert_array_equal(values[1, 2, :, 1], [0, 4, 0, 4])
            fixture.read(base + 4)["contrast"][1, 1, 1, 1] = 6
            with self.assertRaisesRegex(AssertionError, "contrast"):
                verify.reader_tables(fixture, base, key)

    def test_time_rotation_source_orientation_and_direct(self):
        tables = np.zeros((2, 2, 3, 4, 64), dtype=np.int8)
        tables[0, 1, 0, 2, 8 * 5 + 3] = 3
        tables[1, 0, 1, 1, 8 * 2 + 7] = 4
        source = np.zeros((64, 128, 8), dtype=np.int8)
        source[0, 2::8, 7] = 1
        choice = np.zeros((4, 64, 128, 8), dtype=np.int8)
        choice[3, 1, 5::8, 3] = 1
        hits = verify.reader_hits(tables, choice, source)
        self.assertEqual(hits[0, 1, 0, 3, 1], 48)
        self.assertEqual(hits[0, 1, 0].sum(), 48)
        np.testing.assert_array_equal(hits[1, 0, 1, :, 0], 64)
        np.testing.assert_array_equal(hits[:, :, 3, 3, 1], 4096 - 64)
        np.testing.assert_array_equal(hits[:, :, 3, 0, 1], 4096)
        np.testing.assert_array_equal(hits[:, :, 3, :, 0], 4096 - 64)

    def test_transfer_and_unique_are_independent(self):
        hits = np.full((2, 2, 4, 4, 64), 2000, dtype=np.int64)
        hits[:, :, 0, 3] = 2050
        hits[0, 0, 0, 0] = 2030
        hits[0, 1, 0, 0] = 2029
        hits[1, 0, 1, 3] = 2010
        hits[1, 1, 2, 3] = 2009
        result = verify.compare(hits)
        np.testing.assert_array_equal(result["transfer"], [[False, True], [True, True]])
        np.testing.assert_array_equal(result["unique"], [[True, True], [False, True]])
        np.testing.assert_array_equal(
            result["readerDelta"][1, 0] * 4096, [50, 50, 40, 50]
        )
        np.testing.assert_array_equal(result["readerCI"][1, 1, 3] * 4096, [41, 41])

    def test_one_stream_gain_needs_positive_lower_bound(self):
        hits = np.zeros((2, 2, 4, 4, 64), dtype=np.int64)
        hits[1, 0, 0, 3, 0] = 4096
        result = verify.compare(hits)
        self.assertGreater(result["readerDelta"][1, 0, 0], 0.01)
        self.assertEqual(result["readerCI"][1, 0, 0, 0], 0)
        self.assertFalse(result["transfer"].any())
        self.assertFalse(result["unique"].any())


if __name__ == "__main__":
    unittest.main()
