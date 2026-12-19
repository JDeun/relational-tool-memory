"""Exercise publication-independent gates before any signed targets are acquired."""

import unittest

import numpy as np
import rtm_trust_timing_score as test


class Timing(unittest.TestCase):
    def test_consensus(self):
        x = np.array([[0.0, 1.0, 2.0, 3.0]] * 4)[:, None, :]
        self.assertTrue(np.any(test.study.family.combine(x)["rank"]))
        x[0, 0] = x[0, 0][::-1]
        for k in ("agree", "rank"):
            np.testing.assert_array_equal(
                test.study.family.combine(x)[k], np.zeros((1, 4))
            )

    def test_block_order_and_removal(self):
        rng = np.random.default_rng(1250)
        mass = rng.dirichlet(np.ones(32), (256, 3, 16)).reshape(256, 3, 16, 4, 4, 2)
        z = np.zeros((256, 64, 4, 2))
        z[:, :16] = 1 / 8
        z[:, 16:] = mass.sum(3).reshape(256, 48, 4, 2)
        s = np.zeros((256, 64))
        base = test.study.pack(z)
        np.testing.assert_allclose(
            test.study.update(z, mass, test.study.event(s)), base, rtol=0, atol=1e-12
        )
        s[0, 31] = 0.01
        result = test.study.update(z, mass, test.study.event(s)).reshape(256, 64, 2)
        delta = abs(result - base.reshape(256, 64, 2)).max(2)
        self.assertEqual(int((delta > 1e-12).sum()), 16)
        self.assertTrue((delta[0, 32:48] > 1e-12).all())

    def test_safety_gates(self):
        matched = [True, False] * 16
        novel = [False, False, True, True] * 8
        p = np.full((32, 64), 0.5)
        direct = {test.score.DIRECT: p} | {str(i): p for i in range(16)}
        items = [
            {"matched": matched, "data": {"novel": novel}, "predictions": direct}
            for _ in range(4)
        ]
        phase = np.zeros((4, 32, 64), int)
        for i in range(1, 5):
            phase[:, :16, 8 * i : 8 * i + 8] = i
        y = np.zeros_like(phase)
        base = np.full((*y.shape, 2), 0.5)
        targets = {f"x{i}": base for i in range(14)}
        draws = np.ones((10, 64))
        better = base.copy()
        better[..., 0] = 0.4

        def passes(candidate, reference):
            result = test.evaluate(
                items,
                base,
                targets | {"model": candidate},
                y,
                phase,
                {"model": reference},
                draws,
            )
            return result["results"]["model"]["pass"]

        self.assertTrue(passes(better, base[..., 0]))
        self.assertFalse(passes(better, better[..., 0]))
        for mask in (
            phase == 4,
            phase == 2,
            ~np.broadcast_to(np.array(matched)[None, :, None], phase.shape),
        ):
            damaged = better.copy()
            damaged[..., 0][mask] = 0.51
            self.assertFalse(passes(damaged, base[..., 0]))
        damaged = better.copy()
        damaged[..., 1][phase == 1] = 0
        self.assertFalse(passes(damaged, base[..., 0]))
