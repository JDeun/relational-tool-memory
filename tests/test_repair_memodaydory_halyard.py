"""Small manual pairs, separate from the HALYARD study."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_halyard as h


@unittest.skipIf(torch is None, "requires torch")
class Halyard(unittest.TestCase):
    def test_token_selection(self):
        x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        q = torch.eye(2)
        modes = torch.tensor([[1, 0]])
        original = h.write(x, modes, q)
        swapped = h.write(x.flip(1), modes, q)
        torch.testing.assert_close(original, swapped)
        torch.testing.assert_close(original[0, 0, 1], torch.tensor([0.5, 0.5]))
        self.assertGreater(original[0, 0, 0, 1], 0.5)
        torch.testing.assert_close(h.write(x, 1 - modes, q), original.flip(1))

    def test_pair_direction_is_not_correctness(self):
        target = torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        result = h.grade(-target, target)
        self.assertEqual(result["flip"] + result["hold"], 4)
        self.assertEqual(result["hits"] + result["pairs"] + result["quartets"], 0)
        self.assertEqual(h.grade(target, target)["quartets"], 1)

    def test_shared_average(self):
        x = torch.tensor([[[1.0, 1.0], [-1.0, 1.0]]])
        z = h.select(x, torch.tensor([[0, 1]]), torch.zeros(2, 2))
        torch.testing.assert_close(z, torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]))
