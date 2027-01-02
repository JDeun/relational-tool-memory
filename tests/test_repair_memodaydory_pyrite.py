import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_pyrite as p
import torch


class TestPyrite(unittest.TestCase):
    def ratio(self, values, limit):
        base = torch.ones((4, 3), dtype=p.f.u.DT)
        with patch.object(
            p.f, "vectors", side_effect=[base, base * torch.tensor(values)[:, None]]
        ):
            return p.cap_ratio(1, limit)

    def test_half(self):
        self.assertEqual(self.ratio([4] * 4, 2).tolist(), [0.5] * 4)

    def test_none(self):
        self.assertEqual(self.ratio([1] * 4, 2).tolist(), [1] * 4)

    def test_remove(self):
        self.assertEqual(self.ratio([1] * 4, 0).tolist(), [0] * 4)

    def test_per_head(self):
        self.assertEqual(self.ratio([8, 1, 4, 2], 2).tolist(), [0.25, 1, 0.5, 1])
