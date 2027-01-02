import unittest

import rtm_repair_memodaydory_samarium as s
import torch


class Samarium(unittest.TestCase):
    def test_conflict(self):
        z = (-1,) * 4 + (1,) * 5 + (-1,)
        self.assertEqual(s.resolve(z, -1), ((-4, 4, -1), True))
        self.assertEqual(s.resolve(z, 1), ((-4, 4, 1), True))
        self.assertEqual(s.resolve(s.edit(z, 9), -1), ((-4, 4, 2), False))

    def test_no_leak(self):
        z = (1,) * 10
        self.assertEqual(s.resolve(z, -1), s.resolve(z, 1))

    def test_involution(self):
        z = (1,) * 10
        self.assertEqual(s.edit(s.edit(z, 0), 0), z)
        self.assertEqual(s.resolve(s.edit(z, 5), 1), ((4, 2, 2), False))

    def test_tie_and_threshold(self):
        scores = torch.tensor([[0, 0, 1, 1], [-1, -1e-12, 1, 0]], dtype=torch.float64)
        c = s.compare(scores, (0, 2), torch.tensor([0]), torch.tensor([1]))
        self.assertEqual(c["bits_by_q"], [1, 1, 0, 0])
        self.assertEqual(c["score_by_q"], [1, 0, 0, 1])
        self.assertEqual(c["outside"]["bits"], 1)

    def test_storage(self):
        self.assertEqual(
            s.costs("split")["stored_fp64_bytes"],
            4 * s.costs("site0")["stored_fp64_bytes"],
        )
        self.assertEqual(s.costs("split")["edit_products_upper"]["T0"], 48)
