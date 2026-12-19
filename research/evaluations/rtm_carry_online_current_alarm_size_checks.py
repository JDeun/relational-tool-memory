"""R2295–2299. Verify derivative contraction and the first three usable scores."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_size_score as run
import torch


class Size(unittest.TestCase):
    def test_contraction(self):
        g = torch.Generator().manual_seed(229501)
        w, x, h = [
            torch.randn(shape, generator=g, dtype=torch.double)
            for shape in [(2, 8, 8), (7, 2, 8), (4, 8, 8)]
        ]
        z = run.model.write(x, w)
        ref = run.model.net.quadratic(z, h)[:, 3] / 0.7
        b = run.study.matrix(w, h, 0.7)
        torch.testing.assert_close(run.study.contract(x, b), ref, rtol=0, atol=1e-12)
        for j in range(2):
            y = x.clone()
            y[:, j] = 0
            self.assertFalse(run.study.contract(y, b).any())

    def test_first_or_fourth(self):
        z = np.array([[1, -2, 3], [-1, 0, 1], [-1, -1, 0], [-1, -1, -1]])
        np.testing.assert_array_equal(run.decisions(z), np.arange(4))
