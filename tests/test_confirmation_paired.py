import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_paired as m
import torch


class PairedTest(unittest.TestCase):
    def test_neutral_and_withdrawal(self):
        p = torch.tensor([0.1, 0.2], dtype=torch.float64)
        a = torch.zeros(2, 2, dtype=p.dtype)
        common = m.PairedRevision.common(p, p, p, p * 0, p)
        head = m.PairedRevision(torch.eye(36, dtype=p.dtype))

        def read(q, b):
            diff = m.PairedRevision.innovations(p, q, p, p)
            return head(p, head.design(common, diff, a, b))

        torch.testing.assert_close(read(p, a + 1), p[:, None].expand(-1, 36))
        base = read(p + 0.3, a)
        self.assertTrue((base != read(p + 0.3, a + 1)).any())
        self.assertTrue(torch.equal(read(p + 0.3, a), base))
        with self.assertRaises(ValueError):
            head.common(p, -p, p, p * 0, p)

    def test_held_out_and_subsets(self):
        rng = np.random.default_rng(5497)
        x = rng.normal(size=(48, 6))
        y = rng.normal(size=48)
        mats = np.stack(
            [
                v.T @ np.column_stack((v, r))
                for v, r in zip(np.split(x, 4), np.split(y, 4), strict=True)
            ]
        )
        coef = m.solve(mats, 0)
        mats[0] = np.nan
        np.testing.assert_array_equal(m.solve(mats, 0), coef)
        for j, r in enumerate((slice(None), slice(4), slice(4, None))):
            xx = x[12:, r]
            k = xx.shape[1]
            fit = np.linalg.lstsq(
                np.vstack((xx, np.eye(k) * np.sqrt(0.05))),
                np.r_[y[12:], np.zeros(k)],
                rcond=None,
            )[0]
            np.testing.assert_allclose(coef[r, j], fit, atol=1e-12)
        self.assertFalse(coef[4:, 1].any() or coef[:4, 2].any())

    def test_weighting(self):
        z = torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) / 24
        q = np.full((3, 2), 0.5)
        w = np.arange(12).reshape(2, 3, 2) / 20
        y = np.array([0.0, 1.0])
        mtx = np.zeros((4, 5))
        m.add(mtx, z, q, w, y)
        ref = sum(
            w[e, r, n]
            * np.outer(z[r, n].numpy(), np.r_[z[r, n].numpy(), y[n] - q[r, n]])
            / 4
            for e, r, n in np.ndindex(2, 3, 2)
        )
        np.testing.assert_allclose(mtx, ref, atol=1e-14)

    def test_prefix(self):
        ix = np.zeros((2, 2, 256, 9), dtype=int)
        ix[1] = 1
        d = {
            "index": np.array([[0, 0, 0], [0, 0, 0], [12, 13, 14]]),
            "lag": np.array([0, 1, 2]),
        }
        steps = np.zeros((256, 8), dtype=int)
        steps[:, 5:7] = [10, 14]

        def fresh(value):
            g = ix.astype(float) * value
            _, cur, _, gate, active = m.prev.current(ix, g, steps, 0, d)
            return np.stack((cur, gate, active))

        np.testing.assert_array_equal(fresh(1)[:, :2], fresh(0)[:, :2])
        np.testing.assert_array_equal(fresh(1)[:, 2], 1)

    def test_permutation_controls(self):
        table = np.arange(5 * 7 * 16, dtype=float).reshape(5, 7, 2, 8)
        x = m.rotate(table)
        np.testing.assert_array_equal(
            x.numpy(), m.src.refresh.rotate(table)[[0, 2]].reshape(2, 3, 7, 16)
        )
        before, after = m.signals(*x, "left")
        a, b = m.signals(before, after, "right")
        self.assertTrue(torch.equal(torch.stack([a, b]), x))
        self.assertFalse(torch.stack(m.signals(*x, "off")).any())

    def test_reference_axes(self):
        p = np.array([0.1, 0.2, 0.3])
        d = {"first": p, "index": np.array([[0, 0, 0], [0, 0, 0], [0, 1, 2]])}
        lab = {"windows": np.ones((6, 1, 3), dtype=bool), "y": np.array([[1, 0, 1]])}
        q = np.broadcast_to(p + 0.1, (3, 3)).copy()
        w = np.arange(18, dtype=float).reshape(2, 3, 3) / 18
        x = torch.zeros((3, 3, 36), dtype=torch.float64)
        head = m.PairedRevision(torch.zeros((36, 3), dtype=x.dtype))
        out = m.score(d, lab, [(0, 0, x, q, w)], [head])
        np.testing.assert_allclose(out[:, :, 0], out[:, :, -1], atol=1e-14)
        for e in range(2):
            expected = sum(
                w[e, r, n]
                * ((lab["y"][0, n] - p[n]) ** 2 - (lab["y"][0, n] - q[r, n]) ** 2)
                for r, n in np.ndindex(3, 3)
            )
            np.testing.assert_allclose(out[e, 0, -1], expected, atol=1e-14)
