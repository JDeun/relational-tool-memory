import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_eider_read as e
import torch

D = torch.float64


class Fields(unittest.TestCase):
    def test_relative_positions(self):
        x = torch.tensor([[[99.0], [1.0], [3.0], [2.0], [8.0], [5.0], [99.0]]])
        m = torch.tensor(
            [[[0, 1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0]]],
            dtype=torch.bool,
        )
        got = e.position(x, m)
        torch.testing.assert_close(got, torch.tensor([[[5 / 3], [19 / 3], [5.0]]]))
        with self.assertRaises(ValueError):
            e.position(x, m & False)

    def test_terms(self):
        tiny = [
            "one | A take north | B north take | hold",
            "two | B north take | A take north | hold",
        ]
        z = e.lexical(tiny)
        self.assertEqual(z.dtype, np.int32)
        self.assertTrue(np.array_equal(z[0], z[1]))
        a, b, c = z[0]
        self.assertEqual(tuple(a[:2]), tuple(reversed(b[:2])))
        self.assertNotEqual(a[2], b[2])
        self.assertEqual(c.tolist(), [5, 0, 0])
        self.assertEqual(z.shape, (2, 3, 3))

    def test_unknown_norm(self):
        words = torch.tensor(
            [[1, 4, 4, 7, 0], [2, 2, 0, 0, 0], [5, 5, 5, 0, 0]], dtype=torch.int32
        )
        counts = e._counts(words, torch.tensor([1, 2, 5], dtype=torch.int32))
        expected = torch.tensor(
            [[1, 0, 0, 5**0.5], [0, 2, 0, 0], [0, 0, 3, 0]], dtype=D
        )
        torch.testing.assert_close(counts, expected)

    def test_histogram_reference(self):
        ids = torch.tensor([4, 8, 12])
        # Two novel terms occur in the query, including a repeated one.
        rows = torch.tensor(
            [[2, 2, 1, 0], [1, 1, 0, 0], [3, 1, 2, 0], [2, 4, 4, 5]], dtype=torch.int32
        )
        dense = torch.tensor(
            [[1, 2, 0, 0, 0], [2, 0, 0, 0, 0], [1, 1, 1, 0, 0], [0, 1, 0, 2, 1]],
            dtype=D,
        )
        truth = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        for quad in (True, False):
            got = e.lexical_estimate("words", rows, truth, ids, quad, {})
            ref = e.estimate("dense", dense, truth, ids, quad, {})
            for a, b in zip(got[:2], ref[:2], strict=True):
                torch.testing.assert_close(a, b)
            torch.testing.assert_close(got[2](rows[None]), ref[2](dense[None]))


class Nested(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor(
            [
                [1, 0],
                [0, 1],
                [2, 1],
                [1, -1],
                [0, -1],
                [-2, 1],
                [1, 1],
                [-1, -1],
                [3, 1],
            ],
            dtype=D,
        )
        self.y = torch.tensor([1, 0, 1, 0, 1, 1, 0, 0])
        self.ids = torch.tensor([0, 0, 4, 4, 8, 8, 12, 12])

    def test_outer_isolation(self):
        cache = {}
        with patch.object(e, "_solve", wraps=e._solve) as fit:
            test, held, apply = e.estimate("a", self.x, self.y, self.ids, True, cache)
            self.assertEqual(fit.call_count, 4 + 6 + 1)
        self.assertEqual(held.shape, self.y.shape)
        self.assertEqual(test.shape, (1,))
        self.assertEqual(cache["outerTools_a"].tolist(), [0, 4, 8, 12])
        self.assertTrue(torch.equal(test, apply(self.x[-1:])))
        flipped = self.y.clone()
        flipped[:2] = 1 - flipped[:2]
        alt = {}
        other = e.estimate("b", self.x, flipped, self.ids, True, alt)
        self.assertTrue(torch.equal(held[:2], other[1][:2]))
        self.assertEqual(cache["outerScale_a"][0], alt["outerScale_b"][0])
        # Removing the outer tool entirely makes its scale a final scale.
        smaller = {}
        sub = e.estimate(
            "c",
            torch.cat((self.x[2:8], self.x[:2])),
            self.y[2:],
            self.ids[2:],
            True,
            smaller,
        )
        self.assertEqual(smaller["scale_c"][0], cache["outerScale_a"][0])
        torch.testing.assert_close(sub[0], held[:2])

    def test_repeats(self):
        x = self.x.repeat_interleave(2, 0)
        y = self.y.repeat_interleave(2)
        ids = self.ids.repeat_interleave(2)
        for quad in (False, True):
            a = e.estimate("a", self.x, self.y, self.ids, quad, {})
            b = e.estimate("b", x, y, ids, quad, {}, copies=2)
            torch.testing.assert_close(a[0].repeat_interleave(2), b[0])
            torch.testing.assert_close(a[1].repeat_interleave(2), b[1])

    def test_tied_scale(self):
        x = torch.zeros((5, 3))
        arrays = {}
        test, held, _ = e.estimate("z", x, self.y[:4], torch.arange(4), False, arrays)
        self.assertEqual(arrays["scale_z"].item(), 1)
        self.assertEqual(arrays["outerScale_z"].tolist(), [1] * 4)
        self.assertEqual(test.item(), 0.5)
        self.assertTrue((held == 0.5).all())
        with self.assertRaises(ValueError):
            e.estimate("bad", x, self.y[:4], self.ids[:4], False, {})
