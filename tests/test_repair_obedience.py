import itertools
import unittest

import numpy as np
import rtm_repair_obedience_check as check

bound = check.bound
replay = check.prev


class Obedience(unittest.TestCase):
    def test_exhaustive_fractional(self):
        rng = np.random.default_rng(6684)
        for n in range(1, 9):
            answers = np.array(list(itertools.product([-1, 1], repeat=n)))
            for _ in range(5):
                target = rng.choice([-1, 1], size=n)
                edge = rng.integers(-2, 3, size=n) / 2
                reward = 0.61375 + 0.21375 * (answers * edge).mean(1)
                violations = (answers != target).sum(1)
                values = np.array([reward[violations <= k].max() for k in range(n + 1)])
                grid = bound.LIMIT
                result = bound.solve(target, edge, grid)
                np.testing.assert_allclose(
                    result[:, 0],
                    np.interp(grid * n, np.arange(n + 1), values),
                    atol=1e-12,
                    rtol=0,
                )
                self.assertTrue((result[:, 1] <= grid).all())
                self.assertTrue((np.diff(result[:, 2]) <= 1e-12).all())
                np.testing.assert_allclose(
                    result[:, 0], result[:, 3], atol=1e-12, rtol=0
                )

    def test_tie_not_correct(self):
        truth = np.ones(4)
        pred = [[1, -1, -1, 0], [0, 1, 0, -1]]
        score = replay.partition(pred, truth, truth)
        np.testing.assert_allclose(score[1, :3], [0.25, 0.25, 0.25])
        np.testing.assert_allclose(score[1, 4:], 0.21375 * np.array([-1, 2, 0]) / 4)
        for bad in ([-0.1], [1.1], [np.inf]):
            with self.assertRaises(ValueError):
                bound.solve(truth, truth, bad)
        with self.assertRaises(ValueError):
            replay.partition([[2, 0, 1, 0]], truth, truth)

    def test_rebuild_on_pinned_sources(self):
        for i, (module, label) in enumerate(
            [(replay, "replay"), (bound, "bound"), (check, "check")], 6683
        ):
            meta, values = module.report()
            raw = replay.io.load(replay.file(i, label), replay.PINS[i])
            self.assertEqual(meta["run"], i)
            self.assertEqual(set(values), set(raw))
            for k, x in values.items():
                np.testing.assert_allclose(x, raw[k], rtol=0, atol=1e-12)
