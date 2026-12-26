import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_training_phase as s


class TrainingPhase(unittest.TestCase):
    def test_exclusions(self):
        stats = s.tables()
        with self.assertRaises(ValueError):
            s.accumulate(stats, 0, 0, *([None] * 8))
        with self.assertRaises(ValueError):
            s.fit(stats)
        for i in range(4):
            for j in range(4):
                if j != i:
                    stats[0][i, j, :, 0, :, j] = 1
        a = s.fit(stats)
        for f in range(4):
            self.assertTrue((a["values"][f, :, 4:8, f] == 0).all())
        self.assertTrue((a["values"][:, :, :4, 0] == 1).all())
        stats[0][0, 1, :, 0, :, 0] = 1
        b = s.fit(stats)
        np.testing.assert_array_equal(a["values"][1:], b["values"][1:])
        self.assertFalse(np.array_equal(a["values"][0], b["values"][0]))

    def test_weights_and_phase(self):
        rng = np.random.default_rng(5594)
        table = rng.dirichlet(np.ones(6), (2, len(s.VARIANTS)))
        base = rng.dirichlet(np.ones(6), (4, 3, 8)) * 0.7
        extra = rng.dirichlet(np.ones(6), (4, 3, 8)) * 0.3
        stage = np.arange(8) > 5
        pred = s.select(base, extra, stage, table)
        np.testing.assert_allclose(pred.sum(-1), 1)
        np.testing.assert_allclose(pred[0, 1, 4], base[0, 1, 4] + table[0, 0] * 0.3)
        np.testing.assert_allclose(pred[-1, 2, 6], table[1, -1])
        np.testing.assert_allclose(pred[5, 2, 1], table[0, 5])
        with self.assertRaises(ValueError):
            s.select(base, extra, stage.astype(int), table)

    def test_objective(self):
        rng = np.random.default_rng(928)
        rows = 19
        x = rng.random((3, rows, 6))
        a = x[..., 0]
        y = rng.integers(2, size=rows)
        w = rng.random((2, 3, rows))
        base = rng.dirichlet(np.ones(6), (4, 3, rows)) * 0.8
        extra = rng.dirichlet(np.ones(6), (4, 3, rows)) * 0.2
        stage = np.arange(rows) > 8
        stats = s.tables()
        s.accumulate(stats, 1, 2, base, extra, np.arange(rows), stage, x, a, y, w)
        for j in (0, 1):
            m = stats[1][1, 2, j]
            coeff = rng.dirichlet(np.ones(6))
            pred = x @ coeff
            loss = (
                ((pred - y) ** 2 - (a - y) ** 2) * (w.sum(0) / 4) * (stage == j)
            ).sum()
            c = coeff[1:]
            self.assertAlmostEqual(loss, c @ m[:, :5] @ c - 2 * c @ m[:, 5], 12)
