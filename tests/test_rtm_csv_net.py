import unittest

import numpy as np
import torch
from rtm_csv_net import (
    Memory,
    design,
    direct,
    external,
    joint,
    remove,
    statistics,
    weights,
)


class EncoderTest(unittest.TestCase):
    def test_independent(self):
        torch.manual_seed(61)
        m = Memory().eval()
        h = next(design())
        a = statistics(h)
        self.assertTrue(torch.equal(a, statistics(h[::-1])))
        self.assertEqual(tuple(a.shape), (2, 6, 14))
        self.assertTrue(torch.equal(remove(a), torch.zeros_like(a)))
        np.testing.assert_allclose(joint(m(a)), external(h, weights(m)), atol=2e-10)
        self.assertEqual(direct(h), direct(h[::-1]))
        self.assertEqual(tuple(m(torch.stack([a, a])).shape), (2, 16, 4))
        with self.assertRaises(ValueError):
            statistics(h[:5])

    def test_unseen_structure(self):
        x = list(design())
        self.assertEqual(len(x), 16)
        self.assertTrue(set(x).isdisjoint([next(design(False))]))
