"""Synthetic shifts for nine strengths and three independent coefficient banks."""

import unittest

import numpy as np
from rtm_repair_memodaytrustscale_audit import check
from test_repair_memodaycausewrite_audit import example as writer


def example():
    source, train, head = writer()
    raw = {k: source[k].reshape(2, 16, 16, -1) for k in ("x", "z")}
    prob = raw["prob"] = np.random.default_rng(711).random((16, 16))
    prob[0, 0] = 0.5
    x, z = [raw[k].astype(float) for k in ("x", "z")]
    mx, mz = x.mean(0), z.mean(0)
    dx, dz = x[0] - mx, z[0] - mz
    lang = np.tile(np.repeat([0, 1], 4), 2)
    params = {k: val[lang] for k, val in head.items()}

    def read(key, state):
        value = (state - params[key + "_loc"]) / params[key + "_sd"]
        return (value * params[key + "_w"]).sum(-1) + params[key + "_bias"]

    sx, sz = params["avgX_sd"], params["avgZ_sd"]
    ctx = (mx - params["avgX_loc"]) / sx
    raw["grid"] = np.empty((7, 3, 9, 16, 16), np.float32)
    raw["delta"] = np.empty((3, *mx.shape), np.float32)
    raw["moved"] = np.empty_like(raw["delta"])
    for i in range(3):
        parts = []
        for j in range(3):
            a, b, c, v, u = [train[k][i, j] for k in "ABCVU"]
            g = 2 / (1 + np.exp(-(ctx @ b)))
            parts.append(((np.tanh(dx / sx @ a) * g) @ v, np.tanh(ctx @ c) @ u))
        for k, s in enumerate(np.linspace(-2, 2, 9)):
            signed = s * (prob[..., None] >= 0.5)
            extra = [signed * odd + int(s != 0) * even for odd, even in parts]
            shift = signed * dx + sx * extra[0]
            moved = mz + np.tanh(shift)
            sites = np.arange(16) % 9 == (k - 3 * i) % 9
            raw["delta"][i, sites] = shift[sites]
            raw["moved"][i, sites] = moved[sites]
            raw["grid"][:, i, k] = [
                read("avgZ", moved),
                read("avgX", mx + signed * dx + sx * extra[1]),
                read("avgZ", mz + signed * dz + sz * extra[2]),
                read("avgX", mx + signed * dx),
                read("avgZ", mz + signed * dz),
                read("avgZ", mz + shift),
                read("avgZ", mz),
            ]
    raw["live"] = read("avgZ", raw["moved"]).astype(np.float32)
    return raw, train, head


class ScaledReplay(unittest.TestCase):
    def test_all_routes(self):
        errors = check(*example())
        self.assertEqual(errors.shape, (9,))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(errors.max(), 1e-5)

    def test_changed_arms(self):
        for arm in range(7):
            args = example()
            args[0]["grid"][arm, 2, 8, 2, 4] += 0.001
            with self.assertRaises(AssertionError):
                check(*args)

    def test_changed_hooks(self):
        for key, step in (("delta", 0.002), ("moved", 0.1), ("live", 0.001)):
            args = example()
            args[0][key].flat[0] += step
            with self.assertRaises(AssertionError):
                check(*args)

    def test_confidence_and_sign(self):
        raw, train, head = example()
        raw["prob"][0, 0] -= 1e-12
        with self.assertRaises(AssertionError):
            check(raw, train, head)
        raw, train, head = example()
        head["avgX_w"] *= 1e-6
        head["avgX_bias"] *= 1e-6
        raw["grid"][[1, 3]] *= 1e-6
        check(raw, train, head)
        raw["grid"][3, 1, 4, 6, 3] *= -1
        with self.assertRaises(AssertionError):
            check(raw, train, head)

    def test_malformed(self):
        for key in ("prob", "moved", "live", "x", "grid", "delta"):
            args = example()
            args[0][key].flat[0] = np.nan
            with self.assertRaises(ValueError):
                check(*args)
        raw, train, head = example()
        raw["prob"] = raw["prob"].astype(np.float32)
        with self.assertRaises(ValueError):
            check(raw, train, head)
