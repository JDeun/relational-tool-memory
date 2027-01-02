import unittest

import numpy as np
import torch
from rtm_preserve_layer import CAL, HELD_Y, Branch, indices, prompts


def example():
    rg = torch.Generator().manual_seed(21)

    def t(*s):
        return torch.randn(*s, generator=rg, dtype=torch.double)

    return Branch(t(152, 66), t(152, 17), t(5, 17), t(17))


class LayerTest(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(len(prompts()), 152)
        a, b = indices([2, 3, 1, 0] * 2)
        self.assertEqual(len(set(a) & set(CAL)), 24)
        self.assertFalse(set(b) & set(CAL))
        self.assertEqual(len(b), 16 + len(HELD_Y))

    def test_install(self):
        model = example()
        rows = np.arange(9)
        for width in (16, 48):
            w = np.arange(width, dtype=float)
            model.install(w)
            test = model(rows)[0].argmax(1).numpy() == 0
            np.testing.assert_equal(test, model.decisions(rows, [w])[0])
            self.assertEqual(torch.count_nonzero(model.coeff[width:]).item(), 0)
            self.assertEqual(model.coeff.numel(), 48)
