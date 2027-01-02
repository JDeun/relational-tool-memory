import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_fulmar as f
import torch


class Repair(unittest.TestCase):
    def test_rounding(self):
        x = torch.tensor([1.0009, 1.0001, 1.0, 0.0, 16.0, 1e-9], dtype=torch.double)
        expected = torch.tensor([1.0, 1.0, 1.0, 0.0, 16.0, 0.0], dtype=torch.half)
        self.assertTrue(torch.equal(f.lower(x), expected))

    def test_invalid(self):
        for x in [-1, 17, float("nan")]:
            with self.assertRaises(ValueError):
                f.lower(torch.tensor([x]))

    def test_prefix_strict(self):
        cuts = torch.tensor([[0.0, 1.0, 2.0, 4.0, 8.0]]).repeat(4, 1)
        actual = f.r.earliest(torch.tensor([0.0, 1.0, 8.0, 3.0]), cuts)
        self.assertEqual(actual.tolist(), [1, 2, 16, 4])

    def test_resumed_table_index(self):
        table = torch.tensor([[[0.1], [0.8], [0.3], [0.9]]])

        def step(stack, prev, word, site, effect, direct):
            return prev + 1, type("Frame", (), {"hidden": torch.zeros(1, 2)})()

        with (
            patch.object(f.l, "step", step),
            patch.object(f.l, "logits", lambda stack, x: x),
        ):
            end, words, last = f.advance(
                None, 0, table, 1.0, False, 1, 4, torch.tensor([0])
            )
        self.assertEqual([x.item() for x in words], [1, 0, 1])
        self.assertEqual((end, last.item()), (3, 1))

    def test_empty_prefix(self):
        cache, words, last = f.advance(None, 7, None, 1.0, False, 0, 0, 3)
        self.assertEqual((cache, words, last), (7, [], 3))
