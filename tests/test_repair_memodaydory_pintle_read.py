"""Small independent PINTLE text and tensor checks without a real checkpoint."""

import unittest
from itertools import product
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_pintle_read as reader


class Toy:
    def __init__(self):
        self.w = {"model.embed_tokens.weight": torch.arange(24).float().reshape(12, 2)}

    def layer(self, x, i):
        return x + (i + 1)

    def encode(self, s, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected extra tokens")
        return SimpleNamespace(ids=list(map(int, s)))


def _tiny():
    # The two roles deliberately use the same strings within each split.
    a = list(product(["1"], "23", "23", "4567"))
    b = list(product(["8"], "45", "45", "0123"))
    return a + b


@unittest.skipIf(torch is None, "requires torch")
class PintleRead(unittest.TestCase):
    def test_distinct_roles_and_splits(self):
        rows = _tiny()
        keys, lookup = reader._layout(rows, localized=1)
        self.assertEqual(lookup.shape, (32, 3))
        self.assertEqual(len(keys), 16)
        np.testing.assert_array_equal(np.unique(lookup[:16]), np.arange(8))
        np.testing.assert_array_equal(np.unique(lookup[16:]), np.arange(8, 16))
        for idx, (name, *row) in enumerate(rows):
            for role, text in enumerate(row):
                self.assertEqual(keys[lookup[idx, role]], (name, role, text))

    def test_reject_incomplete_or_leaked(self):
        rows = _tiny()
        with self.assertRaises(ValueError):
            reader._layout([rows[1], *rows[1:]], localized=1)
        with self.assertRaises(ValueError):
            reader._layout(rows[:16] * 2, localized=1)
        with self.assertRaises(ValueError):
            reader._layout(rows[:16] + [("9", *r[1:]) for r in rows[:16]], localized=1)
        with self.assertRaises(ValueError):
            reader._layout([("1", "2", " ", "4"), *rows[1:]], localized=1)

    def test_padded_spans(self):
        toy = Toy()
        levels, cost = reader._batch(toy, toy, [("23", 0, "456"), ("7", 2, "8")])
        self.assertEqual(cost.tolist(), [[6, 6, 2, 3], [3, 6, 1, 1]])
        self.assertEqual(tuple(levels.shape), (4, 2, 4))
        self.assertEqual(levels[0].tolist(), [[10, 11, 12, 13], [16, 17, 16, 17]])
        for i, n in enumerate((0, 1, 6, 15)):
            torch.testing.assert_close(levels[i], levels[0] + n)
        with self.assertRaises(ValueError):
            reader._batch(toy, toy, [("12", 1, "")])
