import unittest

import numpy as np
import rtm_repair_memodaydory_birchlakegull as y


class TestBackups(unittest.TestCase):
    def test_timing(self):
        curve = np.maximum(y.GRID, 1 - y.GRID)
        r = np.array([[0.5, 0.5]])
        q = 0.5 * np.array([[[0.61, 0.77], [0.23, 0.39]]])
        answer = y.backup(r, q, np.eye(2)[None], curve)
        np.testing.assert_allclose(
            answer[:, 0], [0.69, 0.69, 0.69, 0.50, 0.77], atol=1e-12
        )

    def test_expansion(self):
        seed = 260366001
        params = y.x.fit(seed)
        _, packs, _ = params
        ch = np.array([[0.7, 0.1], [0.3, 0.9]])
        test = np.arange(1, 37, dtype=float).reshape(3, 3, 2, 2)
        test /= test.sum()
        for n in (0, 3, 4, 5, 12, 16, 17, 18, 21):
            signs = [1] * n
            r, q = y.joint(y.first(test, signs, ch), signs)
            v, w = y.expand(y.first(test, signs, ch), signs)
            np.testing.assert_allclose(v, r, atol=1e-12, rtol=0)
            np.testing.assert_allclose(w, q, atol=1e-12, rtol=0)
            for bit in (0, 1):
                z = packs[0, 0][2][0]
                direct = np.zeros(2)
                for rep, ev in enumerate(z):
                    m = y.u.step(test, ch[1], signs + [bit])
                    for t in (0, 1):
                        nxt = y.u.step(m, ev, signs + [bit, t])
                        direct[t] += (y.u.mode(m) @ ev) * np.interp(
                            y.u.mode(nxt)[1], y.GRID, packs[0, 0][0]
                        )
                self.assertAlmostEqual(
                    y.backup(r, q, z[None], packs[0, 0][0])[0, 2 * bit + 1],
                    direct.max(),
                    places=11,
                )
        row = y.x.compare(seed, 6, *params, y.ARMS, y.choose, "full")
        self.assertEqual(row["diag"]["live"], 22)
