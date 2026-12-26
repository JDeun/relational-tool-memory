"""Tiny toy inputs only, without a checkpoint, device or panel."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_spar_capture as capture


class Numbers:
    def __init__(self):
        self.calls = []

    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special token")
        self.calls.append(text)
        return SimpleNamespace(ids=[int(x) for x in text.split()])


class ToyPrefix:
    def __init__(self):
        x = torch.arange(1100, dtype=torch.float32)
        self.w = {"model.embed_tokens.weight": torch.stack((x, 2 * x), dim=1)}
        self.visited = []

    def layer(self, x, j):
        self.visited.append(j)
        return x + (j + 1)


@unittest.skipIf(torch is None, "requires PyTorch")
class TestSparCapture(unittest.TestCase):
    def setUp(self):
        self.net = ToyPrefix()
        self.tok = Numbers()
        self.rows = [["13 27", "4 6", "8 10 11", "2"], ["15", "3", "5", "7 9"]]

    def test_edges(self):
        batch, spans, lengths = capture._pack(self.tok, self.rows)
        self.assertEqual(self.tok.calls, self.rows[0] + self.rows[1])
        self.assertEqual(spans, [[(3, 5), (5, 8), (8, 9)], [(2, 3), (3, 4), (4, 6)]])
        self.assertEqual(batch.shape, (2, 9))
        self.assertEqual(batch[0].tolist(), [1, 13, 27, 4, 6, 8, 10, 11, 2])
        self.assertEqual(batch[1].tolist(), [1, 15, 3, 5, 7, 9, 0, 0, 0])
        self.assertEqual(lengths.tolist(), [9, 6])
        self.assertEqual(lengths.dtype, torch.int64)

    def test_locations_and_means(self):
        text, bag, lengths = capture._batch(self.net, self.tok, self.rows)
        self.assertEqual(self.net.visited, list(range(6)))
        self.assertEqual(text.shape, (2, 5, 3, 4))
        self.assertEqual(text.dtype, torch.float32)
        self.assertEqual(bag.dtype, torch.float32)
        self.assertEqual(bag.shape, (2, 3, 1024))
        self.assertEqual(bag.sum(2).tolist(), [[2, 3, 1], [1, 1, 2]])
        self.assertEqual(lengths.tolist(), [9, 6])
        expected = torch.tensor(
            [
                [[5, 10, 6, 12], [29 / 3, 58 / 3, 11, 22], [2, 4, 2, 4]],
                [[3, 6, 3, 6], [5, 10, 5, 10], [8, 16, 9, 18]],
            ],
            dtype=torch.float32,
        )
        for i, offset in enumerate((0, 1, 6, 15, 21)):
            torch.testing.assert_close(text[:, i], expected + offset)
        for token in (0, 1, 13, 27, 15):
            self.assertEqual(float(bag[:, :, token].sum()), 0.0)

    def test_modulo_counts(self):
        _, bag, _ = capture._batch(
            self.net, self.tok, [["3", "1027 3 3", "1024", "1 1025"]]
        )
        self.assertEqual(bag[0, 0, 3].item(), 3)
        self.assertEqual(bag[0, 1, 0].item(), 1)
        self.assertEqual(bag[0, 2, 1].item(), 2)
        self.assertEqual(float(bag.sum()), 6.0)

    def test_bypass_and_signed_zero(self):
        texts = ["2 3", "4", "5 6 7"]
        bits = capture._bypass(self.net, self.tok, texts)
        self.assertEqual(bits.tolist(), [True] * 3)
        self.assertEqual(bits.dtype, torch.bool)
        # Bitwise comparison distinguishes signed zeros even though -0.0==0.0.
        plain = torch.zeros((3, 4, 2))
        observed = plain.clone()
        observed[0, 1, 0] = -0.0
        observed[1, 3, 0] = 1  # padded
        calls = [(plain, None), (observed, torch.zeros((3, 5, 1, 4)))]
        with patch.object(capture, "_prefix", side_effect=calls):
            self.assertEqual(
                capture._bypass(self.net, self.tok, texts).tolist(), [False, True, True]
            )

    def test_invalid(self):
        for bad in (["2", "3", "4"], ["2", "  ", "5", "1"], ["3", "4", "5", "-1"]):
            with self.assertRaises(ValueError):
                capture._pack(self.tok, [bad])
        self.net.w["model.embed_tokens.weight"][4, 1] = float("inf")
        with self.assertRaises(ValueError):
            capture._batch(self.net, self.tok, self.rows)
        with self.assertRaises(ValueError):
            capture._summarize(torch.zeros((1, 2, 3)), [[(1, 1)]])
