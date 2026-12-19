import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_secondary as s
import torch


class TransferTest(unittest.TestCase):
    def test_sources(self):
        paths = s.fixed.transfer.mapping()
        self.assertEqual(len(set(paths.values())), 16)
        for p in paths.values():
            self.assertTrue(s.fixed.transfer.verify(p).is_file())
        with self.assertRaises(KeyError):
            s.fixed.transfer.read("5400-confirmation-outcomes")

    def test_paths(self):
        rows = np.array([[0, 0, 0], [0, 1, 2], [5, 5, 6]])
        d = {"first": np.array([0.3, 0.1, 0.9]), "weight": np.ones(3), "index": rows}
        q = np.array([[0.2, 0.1, 0.4], [0.3, 0.6, 0.2], [0.5, 0.8, 0.7]])
        r = q * 0.7
        weight = np.full((2, 3, 3), 1 / 3)
        w = np.ones((256, 9))
        a = np.zeros((8, 256, 9))
        a[6] = 1
        a[5] = 0.5
        stream = [(0, 0, None, q, weight)]

        def model(q, x):
            return torch.tensor(np.repeat(r[..., None], 3, -1))

        out = s.fixed.conditional(d, stream, [model], (w, a, a * a))
        for n, z in [(4, q), (5, (q + r) / 2), (6, r)]:
            for y in (0, 1):
                direct = (d["first"] - y) ** 2 - ((z - y) ** 2).mean(0)
                np.testing.assert_allclose(
                    out[0, 0, 5:7, 0, n, y], [direct[:2].sum(), direct[-1]], atol=1e-14
                )

    def test_axes(self):
        x = np.zeros((2, 2, 256, 64, s.N, 8, 2))
        x[1, 0, 225, 2, 1, 2, 1] = 3
        x[1, 0, 225, 2, 1, 2, 0] = -2
        y = np.zeros((256, 64))
        masks = {k: np.ones_like(y, dtype=bool) for k in s.trial.score.WINDOWS}
        for label, answer in [(0, -2), (1, 3)]:
            y[225, 2] = label
            blocks, totals, counts = s.panel(x, y, masks)
            self.assertEqual(np.count_nonzero(blocks), 1)
            self.assertEqual(blocks[1, 3, 1, 0, 1, 2], answer / 2048)
            np.testing.assert_array_equal(totals[1, :, 1, 0, 1, 2], answer)
            np.testing.assert_array_equal(counts, 8192)
        y[225, 2] = 2
        with self.assertRaises(ValueError):
            s.panel(x, y, masks)
