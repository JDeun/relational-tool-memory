"""Synthetic training diagnostics. No model responses or archived data needed."""

import unittest

import numpy as np
from rtm_repair_memodaycausewrite_fitcheck import check


def fixture(i):
    # Use seven active coordinates and embed them in the actual model width.
    rng = np.random.default_rng(962001 + i)
    width = (1024, 1536)[i]

    def draw(*shape):
        return rng.normal(0, 0.35, size=shape).astype(np.float32)

    def embed(a, fill=0.0):
        out = np.full((*a.shape[:-1], width), fill, dtype=a.dtype)
        out[..., : a.shape[-1]] = a
        return out

    x, z = draw(2, 96, 16, 7), draw(2, 96, 16, 7)
    labels = rng.random((96, 16, 2)) > 0.5
    bank = {"qg"[i] + "_x": embed(x), "qg"[i] + "_z": embed(z), "labels": labels}
    a, b, c = draw(3, 3, 3, 7, 4)
    v, u = draw(2, 3, 3, 4, 7)
    raw = {
        k: embed(t.swapaxes(-2, -1)).swapaxes(-2, -1)
        for k, t in zip("ABC", (a, b, c), strict=True)
    }
    raw.update(V=embed(v), U=embed(u))
    head = {}
    lang = np.tile(np.repeat([0, 1], 4), 2)
    normalized = []
    for name, pair in (("avgX", x), ("avgZ", z)):
        loc, sd, w = draw(3, 2, 7).astype(float)
        sd = np.abs(sd) + 0.6
        head[name + "_loc"] = embed(loc)
        head[name + "_sd"] = embed(sd, 1.0)
        head[name + "_w"] = embed(w)
        head[name + "_bias"] = draw(2).astype(float)
        normalized.append((pair - loc[lang]) / sd[lang])

    loss = np.zeros((3, 3, 49, 3), np.float32)
    pred = draw(3, 3, 2, 96, 16)
    sign = np.array([-1.0, 1.0])[:, None, None, None]
    y = 2.0 * labels - 1.0
    center = normalized[0].mean(0)
    diff = normalized[0][0] - center
    for k, q in enumerate((0.93, 0.74, 0.83)):
        p = (1.0 + sign[..., 0] * (2 * q - 1.0)) / 2
        target = p * y[..., 0] + (1.0 - p) * y[..., 1]
        for reader in range(3):
            r = np.tanh(diff @ a[k, reader]) * 2 / (1 + np.exp(-center @ b[k, reader]))
            extra = (
                sign * (r @ v[k, reader])
                + np.tanh(center @ c[k, reader]) @ u[k, reader]
            )
            if reader:
                name = ("avgX", "avgZ")[reader - 1]
                moved = normalized[reader - 1][::-1] + extra
                pred[k, reader] = (moved * head[name + "_w"][lang, :7]).sum(-1) + head[
                    name + "_bias"
                ][lang]
            mse = np.square(pred[k, reader] - target).mean()
            penalty = np.square(extra).mean() * 7 / width
            loss[k, reader, -1] = mse + 0.01 * penalty, mse, penalty
    loss[..., :-1, :2] = 0.5
    raw.update(
        loss=loss,
        fitPred=pred,
        grad=np.ones((3, 3, 48), np.float32),
        ns=np.ones((3, 3, 3), np.int64),
        base=np.ones((3, 3), np.int64),
    )
    return raw, bank, i, head


class TrainingAudit(unittest.TestCase):
    def test_replay(self):
        for i in (0, 1):
            error = check(*fixture(i))
            self.assertEqual(error.shape, (3, 3))
            self.assertEqual(error.dtype, np.float64)
            self.assertLess(error.max(), 1e-5)

    def test_no_convergence_gate(self):
        raw, *rest = fixture(0)
        raw["loss"][:, :, 0, :2] = 0.0
        check(raw, *rest)
        raw["loss"][0, 0, 21, 0] += 0.1
        with self.assertRaises(AssertionError):
            check(raw, *rest)

    def test_components(self):
        raw, *rest = fixture(0)
        for key, idx in (
            ("U", (1, 0, 0, 0)),
            ("V", (2, 1, 1, 0)),
            ("fitPred", (0, 0, 0, 0, 0)),
            ("fitPred", (1, 2, 1, 1, 1)),
        ):
            with self.subTest(key=key, idx=idx):
                changed = raw[key].copy()
                changed[idx] += 100.0
                with self.assertRaises(AssertionError):
                    check({**raw, key: changed}, *rest)

    def test_invalid_inputs(self):
        raw, bank, i, head = fixture(1)
        for key, bad in (
            ("ns", 0),
            ("base", -1),
            ("loss", np.nan),
            ("grad", -1.0),
            ("fitPred", np.inf),
        ):
            changed = raw[key].copy()
            changed.flat[0] = bad
            with self.assertRaises(ValueError):
                check({**raw, key: changed}, bank, i, head)
        with self.assertRaises(ValueError):
            check(raw, {**bank, "labels": bank["labels"].astype(float)}, i, head)
        with self.assertRaises(ValueError):
            check(raw, bank, 2, head)
