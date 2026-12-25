"""Fabricated FP32 edge cases and exact byte layout for sparse rollback."""

import struct
import unittest

import numpy as np
from rtm_repair_memodaydory_undo_codec import decode, encode


def _float(*words):
    return np.asarray(words, dtype=np.uint32).reshape(1, -1).view(np.float32)


class UndoCodecTest(unittest.TestCase):
    def test_exact_layout_including_partial_bytes_and_signed_zeros(self):
        # Changed positions 0, 2, 3, 5, 7, 8. Tags 0, 1, 2, 1, 2, 0.
        current = _float(1, 5, 0, 0, 8, 0x80000000, 6, 0x40200000, 0x80000001)
        original = _float(0, 5, 1, 0x80000000, 8, 0x80000001, 6, 0x12345678, 0x80000000)
        record = bytes([0b10101101, 1, 0b01100100, 0b00000010]) + struct.pack(
            "<II", 0x80000000, 0x12345678
        )
        self.assertEqual(encode(original, current), record)
        self.assertEqual(decode(current, record).tobytes(), original.tobytes())

    def test_negative_words_follow_bit_pattern_not_float_order(self):
        current = _float(0xBF800000, 0xBF800000, 0x80000000, 0)
        original = _float(0xBF800001, 0xBF7FFFFF, 0, 0x80000000)
        record = bytes([15, 0b10100001]) + struct.pack("<II", 0, 0x80000000)
        self.assertEqual(encode(original, current), record)
        self.assertEqual(decode(current, record).tobytes(), original.tobytes())

    def test_noncontiguous_real_add_then_subtract_and_independence(self):
        x = np.arange(117, dtype=float).reshape(9, 13)
        original = np.cos(x * 0.13).astype(np.float32).T[::-1]
        delta = (3 * np.sin(x)).astype(np.float32)
        subtracted = ((original.T + delta) - delta).T
        saved = subtracted.tobytes()
        self.assertNotEqual(original.tobytes(), saved)
        self.assertFalse(original.flags.c_contiguous)
        self.assertFalse(subtracted.flags.c_contiguous)
        subtracted.flags.writeable = False
        record = encode(original, subtracted)
        result = decode(subtracted, record)
        self.assertEqual(result.tobytes(), original.tobytes())
        self.assertEqual(result.shape, original.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertFalse(np.shares_memory(result, subtracted))
        result.fill(2)
        self.assertEqual(subtracted.tobytes(), saved)

    def test_unchanged_record_and_word_count_boundaries(self):
        for n in range(1, 34):
            z = np.zeros((1, n), np.float32)
            record = encode(z, z)
            self.assertEqual(record, bytes((n + 7) // 8))
            self.assertFalse(np.shares_memory(decode(z, record), z))
            y = np.arange(1, n + 1, dtype=np.uint32).reshape(1, n).view(np.float32)
            payload = encode(y, z)
            self.assertEqual(len(payload), (n + 7) // 8 + (n + 3) // 4 + 4 * (n - 1))
            self.assertEqual(decode(z, payload).tobytes(), y.tobytes())

    def test_invalid_lengths_bits_tags_and_literals(self):
        z = _float(0)
        literal = bytes([1, 2]) + struct.pack("<I", 0x80000000)
        for bad in (
            *[literal[:i] for i in range(len(literal))],
            literal + bytes([0]),
            bytes([0, 0]),
            bytes([2]),
            bytes([1, 5]),
            bytes([1, 3]),
            bytes([1, 0]),  # zero minus one cannot wrap
            *[
                bytes([1, 2]) + struct.pack("<I", value)
                for value in (0, 1, 0x7F800000, 0xFFFFFFFF)
            ],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode(z, bad)
        for high in (0x7F7FFFFF, 0xFF7FFFFF):
            with self.assertRaises(ValueError):
                decode(_float(high), bytes([1, 1]))
        with self.assertRaises(ValueError):
            decode(_float(9), bytes([1, 2]) + struct.pack("<I", 8))
        with self.assertRaises(TypeError):
            decode(z, "wrong")

    def test_reject_malformed_matrices(self):
        x = np.zeros((2, 3), dtype=np.float32)
        for bad in (
            None,
            x.astype(float),
            x[:0],
            x[0],
            x[..., None],
            x * np.nan,
            _float(0xFF800000),
        ):
            with self.assertRaises(ValueError):
                encode(bad, x)
            with self.assertRaises(ValueError):
                encode(x, bad)
            with self.assertRaises(ValueError):
                decode(bad, b"")
        with self.assertRaises(ValueError):
            encode(x, x.T)
