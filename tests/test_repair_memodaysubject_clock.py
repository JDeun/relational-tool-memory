"""Exercise paired timing decisions on a nonlinear synthetic CPU tail."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import rtm_repair_memodaysubject_clock as clock


class Tail:
    def replay(self, h, skip, aux):
        return h.tanh() + skip + aux

    def project(self, z):
        return z


@unittest.skipIf(torch is None, "Requires PyTorch")
class SubjectClockTest(unittest.TestCase):
    def test_against_all_four_states(self):
        rng = np.random.default_rng(23)
        tail = Tail()
        rec = {
            key: torch.from_numpy(rng.normal(size=(256, 8)).astype(np.float32))
            for key in ("h", "skip", "aux")
        }
        center = rec["h"].mean(0)
        w, linear, writer = (
            torch.from_numpy(rng.normal(size=(n, 8)).astype(np.float32))
            for n in (2, 2, 8)
        )
        swap = rng.permutation(256)
        swap = swap[np.argsort(swap) ^ 1]
        factors = rng.choice([-1, 1], size=(256, 32, 2))
        states = np.tile([[0, 0], [0, 1], [1, 0], [1, 1]], (32, 1, 1))
        dates = (np.arange(32)[:, None] + [0, 5]) % 8
        ep = {
            "base": np.zeros((32, 2), dtype=np.int64),
            "newProbe": np.tile([1, 0], (32, 1)),
            "current": states,
            "dates": dates,
        }
        score, direct, _ = clock.layer.grid_scores(tail, rec, center, w, linear)
        basis = score[:, :2]  # exercise noncontiguous views
        result = clock.benchmark(
            tail, rec, ep, center, w, linear, writer, basis, "cpu", factors, swap
        )
        self.assertEqual(set(result), {"time", "timedPred", "order", "plan"})
        self.assertEqual(result["time"].shape, (128, 4, 4))
        self.assertTrue(np.all(result["time"][..., 2:] == 0))
        order, plan = clock.design()
        np.testing.assert_array_equal(result["order"], order)
        np.testing.assert_array_equal(result["plan"], plan)
        ids = np.arange(256)
        bits = (factors[ids, order // 4] < 0) ^ states.reshape(-1, 2)[order]
        code = bits @ [2, 1]
        inverse = bits @ [1, 2]
        np.testing.assert_array_equal(np.unique(code), np.arange(4))

        def choose(grid, paired=True):
            margin = grid[ids, code]
            if paired:
                margin = margin + grid[swap, inverse]
            return dates[order // 4, (margin.numpy() < 0).astype(int)]

        values = clock.scope.all_days(tail, rec, writer, "internal").argmax(-1).numpy()
        paired, ordinary = choose(score), choose(score, False)
        self.assertTrue(np.any(paired != ordinary))
        self.assertTrue(np.any(values[ids, paired] != paired))
        expected = np.stack(
            (values[ids, paired], values[ids, ordinary], choose(direct), paired)
        )
        expected = expected.reshape(4, 32, 8).swapaxes(0, 1)
        np.testing.assert_array_equal(result["timedPred"], np.tile(expected, (4, 1, 1)))
