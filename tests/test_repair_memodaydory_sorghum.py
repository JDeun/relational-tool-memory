import unittest

import rtm_repair_memodaydory_sorghum as s
import torch


class TestRead(unittest.TestCase):
    def test_higher_third(self):
        terms = [{"choices": [0, 1, 2], "difference": [[0, 2, 0], [-3, 0, 10]]}]
        x = torch.tensor([[0.25, 0.5]], dtype=s.DT)
        old = torch.ones(1, 4, 3, 2, dtype=s.DT)
        idx, check, _ = s.reader(s.design(terms), x, "double", old)
        self.assertEqual(idx.item(), 2)
        self.assertFalse(check.item())
        self.assertTrue((old == 1).all())

    def test_close(self):
        terms = [{"choices": [0, 1], "difference": [[-1, 2, 0]]}]
        x = torch.zeros((1, 2), dtype=s.DT)
        _, check, _ = s.reader(s.design(terms), x, "center")
        self.assertTrue(check.item())

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            s.encode([(129, 0)], "center")
