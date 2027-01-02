"""Synthetic endpoint, loss, mask and resource checks for four-route fitting."""

import unittest

import numpy as np
from rtm_repair_memodaymatchedfit_audit import check


def example(i=0, masked=False):
    rng = np.random.default_rng(131 + i)
    width = (1024, 1536)[i]
    n = 7

    def draw(*shape):
        return rng.normal(0, 0.4, shape).astype(np.float32)

    def embed(x, fill=0.0):
        values = np.full((*x.shape[:-1], width), fill, x.dtype)
        values[..., :n] = x
        return values

    x, z = draw(2, 96, 16, n), draw(2, 96, 16, n)
    labels = rng.random((96, 16, 2)) > 0.5
    mask = rng.random((96, 16)) > 0.45
    if masked:
        mask.fill(False)
    pack = {"qg"[i] + "_x": embed(x), "qg"[i] + "_z": embed(z), "labels": labels}
    head = {}
    language = np.tile(np.repeat([0, 1], 4), 2)
    pairs = []
    for key, pair in (("avgX", x), ("avgZ", z)):
        loc, sd, w = draw(3, 2, n).astype(float)
        sd = np.abs(sd) + 0.7
        head[key + "_loc"] = embed(loc)
        head[key + "_sd"] = embed(sd, 1.0)
        head[key + "_w"] = embed(w)
        head[key + "_bias"] = draw(2).astype(float)
        pairs.append((pair - loc[language]) / sd[language])

    a, b, c = draw(3, 3, 4, n, 4)
    v, u = draw(2, 3, 4, 4, n)
    raw = {
        key: embed(t.swapaxes(-2, -1)).swapaxes(-2, -1)
        for key, t in zip("ABC", (a, b, c), strict=True)
    }
    raw.update(V=embed(v), U=embed(u))
    sign = np.array([-1.0, 1.0])[:, None, None, None]
    s = sign * 2 * mask[..., None]
    center = pairs[0].mean(0)
    diff = pairs[0][0] - center
    y = 2.0 * labels - 1.0
    pred = np.empty((2, 3, 4, 2, 96, 16), np.float32)
    loss = np.zeros((3, 4, 49, 3), np.float32)
    loss[:, :, 1:-1, :2] = 0.5
    for bank, q in enumerate((0.93, 0.74, 0.83)):
        p = (1 + sign[..., 0] * (2 * q - 1)) / 2
        target = p * y[..., 0] + (1 - p) * y[..., 1]
        for j in range(4):
            k = bank, j
            h = np.tanh(diff @ a[k]) * 2 / (1 + np.exp(-center @ b[k]))
            residual = s * (h @ v[k]) + np.tanh(center @ c[k]) @ u[k]
            for step, extra in ((0, np.zeros_like(residual)), (-1, residual)):
                key = "avgX" if j == 2 else "avgZ"
                pair = pairs[int(j == 3)]
                state = pair.mean(0) + s * (pair[0] - pair[1]) / 2 + extra
                if j == 0:
                    state = np.tanh(state)
                if j == 1:
                    state = np.tanh(state[:, None] + pair - pair.mean(0)).mean(1)
                score = (state * head[key + "_w"][language, :n]).sum(-1) + head[
                    key + "_bias"
                ][language]
                pred[step, bank, j] = score
                mse = np.square(score - target).mean()
                penalty = np.square(extra).mean() * n / width
                loss[bank, j, step] = mse + 0.01 * penalty, mse, penalty
    raw.update(
        loss=loss,
        initialPred=pred[0],
        fitPred=pred[1],
        grad=np.ones((3, 4, 48), np.float32),
        ns=np.ones((3, 4, 3), np.int64),
        base=np.ones((3, 4), np.int64),
    )
    return raw, pack, i, head, mask


class MatchedFitAudit(unittest.TestCase):
    def test_both_backbones(self):
        for i in (0, 1):
            error = check(*example(i))
            self.assertEqual(error.shape, (3, 4))
            self.assertEqual(error.dtype, np.float64)
            self.assertLess(error.max(), 1e-5)

    def test_even_always_active(self):
        raw, *rest = example(masked=True)
        check(raw, *rest)
        raw["V"].fill(0)
        check(raw, *rest)
        raw["U"].fill(0)
        with self.assertRaises(AssertionError):
            check(raw, *rest)

    def test_perturbations(self):
        raw, *rest = example()
        for key, index in (
            ("loss", (1, 2, 20, 0)),
            ("loss", (2, 3, 0, 2)),
            ("initialPred", (0, 1, 1, 1, 1)),
            ("initialPred", (2, 3, 0, 0, 0)),
            ("fitPred", (1, 1, 1, 3, 2)),
            ("fitPred", (1, 2, 0, 0, 2)),
            ("V", (1, 0, 1, 0)),
            ("U", (0, 1, 2, 3)),
        ):
            with self.subTest(key=key, index=index):
                changed = raw[key].copy()
                changed[index] += 100
                with self.assertRaises(AssertionError):
                    check({**raw, key: changed}, *rest)
        with self.assertRaises(AssertionError):
            check(raw, *rest[:-1], ~rest[-1])

    def test_invalid(self):
        raw, *rest = example()
        for key, bad in (
            ("base", 0),
            ("ns", -1),
            ("grad", np.nan),
            ("loss", -0.1),
            ("fitPred", np.inf),
            ("initialPred", np.nan),
        ):
            changed = raw[key].copy()
            changed.flat[0] = bad
            with self.assertRaises(ValueError):
                check({**raw, key: changed}, *rest)
        with self.assertRaises(ValueError):
            check(raw, *rest[:-1], rest[-1].astype(float))
