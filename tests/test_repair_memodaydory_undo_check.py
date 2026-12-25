"""Small binary32 examples with lost values on both sides of a pair."""

import unittest

import numpy as np
from rtm_repair_memodaydory_undo_check import verify


def sample():
    x = np.zeros((2, 2, 16), np.float32)
    x[0, 0, [0, 7, 8]] = [1, -2, 3]
    x[0, 1, 15] = -1
    x[1, 0, 13] = -0.0
    x[1, 1, 6] = -0.0
    step = np.zeros((2, 16), np.float32)
    step[0] = 2**27
    step[1, 6] = -0.0
    change = np.stack((step, -step), axis=1)
    written = x + change
    naive = written - change
    mask = np.array([[[129, 1], [0, 128]], [[0, 32], [64, 0]]], np.uint8)
    saved = np.array([1, -2, 3, -1, -0.0, -0.0], np.float32)
    return [x, step, written, naive, mask, saved]


class UndoCheck(unittest.TestCase):
    def test_bit_order_and_payload_order(self):
        arrays = sample()
        self.assertIs(verify(*arrays), True)
        self.assertIs(verify(*(np.asfortranarray(a) for a in arrays)), True)

    def test_exact_subnormal_and_empty_payload(self):
        tiny = np.finfo(np.float32).smallest_subnormal
        x = np.full((1, 2, 8), tiny, np.float32)
        step = np.full((1, 8), tiny, np.float32)
        written = np.stack((step + step, np.zeros_like(step)), axis=1)
        mask = np.zeros((1, 2, 1), np.uint8)
        empty = np.empty(0, np.float32)
        self.assertIs(verify(x, step, written, x, mask, empty), True)

    def test_ties_round_to_even_before_undo(self):
        x = np.ones((1, 2, 8), np.float32)
        x[0, 1] = 1 + 2**-23
        step = np.full((1, 8), 2**-24, np.float32)
        # Both write directions land halfway between 1 and its successor.
        written = np.ones_like(x)
        naive = written.copy()
        naive[0, 0] = 1 - 2**-24
        mask = np.full((1, 2, 1), 255, np.uint8)
        self.assertIs(verify(x, step, written, naive, mask, x.ravel()), True)

    def test_each_field_checked(self):
        for index in range(6):
            with self.subTest(index=index), self.assertRaises(ValueError):
                arrays = sample()
                arrays[index].flat[0] = 7
                verify(*arrays)

    def test_signed_zero_checked_at_each_store(self):
        for index in (0, 2, 3, 5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                arrays = sample()
                if index == 5:
                    arrays[5][-1] = 0.0
                else:
                    arrays[index][1, 0, 13] *= -1
                verify(*arrays)

    def test_incorrect_mask_and_payload(self):
        for mutation in ("missing", "extra", "wrong_order", "false_mark", "omitted"):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                arrays = sample()
                if mutation == "missing":
                    arrays[5] = arrays[5][:-1]
                elif mutation == "extra":
                    arrays[5] = np.concatenate((arrays[5], arrays[5][:1]))
                elif mutation == "wrong_order":
                    arrays[5][[1, 2]] = arrays[5][[2, 1]]
                elif mutation == "false_mark":
                    arrays[4][0, 0, 0] |= 2
                    arrays[5] = np.insert(arrays[5], 1, 0.0)
                else:
                    arrays[4][0, 0, 0] ^= 1
                    arrays[5] = arrays[5][1:]
                verify(*arrays)

    def test_invalid_types_shapes_and_nonfinite(self):
        for i, a in enumerate(sample()):
            bad = [a.tolist(), a.astype(np.float64), a[..., None], a[:-1]]
            if i != 4:
                for v in (np.nan, np.inf, -np.inf):
                    b = a.copy()
                    b.flat[0] = v
                    bad.append(b)
            for replacement in bad:
                with self.subTest(index=i), self.assertRaises(ValueError):
                    arrays = sample()
                    arrays[i] = replacement
                    verify(*arrays)
        for shape in ((0, 2, 8), (2, 2, 0), (1, 1, 8), (1, 2, 7)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                verify(np.zeros(shape, np.float32), *sample()[1:])

    def test_reject_overflow(self):
        arrays = sample()
        arrays[0][0, 0, 0] = arrays[1][0, 0] = np.finfo(np.float32).max
        with self.assertRaises(ValueError):
            verify(*arrays)
