"""Synthetic checks of the learned writer and all live score paths."""

import unittest

import numpy as np
from rtm_repair_memodaywriter_audit import check


def example():
    rng = np.random.default_rng(9550)
    d = 7

    def rand(*shape):
        return rng.normal(0, 0.5, shape).astype(np.float32)

    fit = {k: rand(3, d, 4) for k in "AB"} | {k: rand(3, 4, d) for k in "VU"}
    heads = {}
    for name in ("avgX", "avgZ"):
        heads[f"{name}_loc"] = rand(2, d).astype(float)
        heads[f"{name}_sd"] = 0.5 + np.abs(rand(2, d).astype(float))
        heads[f"{name}_w"] = rand(2, d).astype(float)
        heads[f"{name}_bias"] = rand(2).astype(float)
    lang = np.arange(64) % 2

    def coeff(name, key):
        return heads[name + "_" + key][lang, None]

    def project(name, value):
        standardized = (value - coeff(name, "loc")) / coeff(name, "sd")
        return (standardized * coeff(name, "w")).sum(-1) + coeff(name, "bias")

    x, z = rand(2, 64, 4, d), rand(2, 64, 4, d)
    moved = rand(2, 9, 64, 4, d)
    s = np.arange(-4, 5).reshape(9, 1, 1, 1) / 4
    mx, mz = x.mean(0, dtype=float), z.mean(0, dtype=float)
    dx, dz = x[0] - mx, z[0] - mz
    sx, sz = coeff("avgX", "sd"), coeff("avgZ", "sd")
    adapted = []
    for i in range(3):
        g = ((mx - coeff("avgX", "loc")) / sx) @ fit["B"][i]
        r = np.tanh((dx / sx) @ fit["A"][i]) * 2 / (1 + np.exp(-g))
        adapted.append(
            np.stack(
                [
                    r @ (fit["V"][i].astype(float) + (1 - abs(p)) * fit["U"][i])
                    for p in s.ravel()
                ]
            )
        )
    shift = s * (dx + sx * adapted[0])
    scores = np.stack(
        [
            project("avgZ", moved[0]),
            project("avgZ", moved[1]),
            project("avgZ", mz + 0 * s),
            project("avgX", mx + s * (dx + sx * adapted[1])),
            project("avgZ", mz + s * (dz + sz * adapted[2])),
            project("avgX", mx + s * dx),
            project("avgZ", mz + s * dz),
            project("avgZ", mz + shift),
        ]
    )
    raw = {
        "x": x,
        "z": z,
        "moved": moved,
        "change": shift.astype(np.float32),
        "pred": scores.reshape(8, 9, 16, 16).astype(np.float32),
    }
    return raw, fit, heads


class WriterAudit(unittest.TestCase):
    def test_replay_both_languages(self):
        errors = check(*example())
        self.assertEqual(errors.shape, (8,))
        self.assertLess(errors.max(), 1e-5)

    def test_tampered_shift_and_gate(self):
        raw, fit, heads = example()
        raw["change"][1, 3, 0, 5] += 0.01
        with self.assertRaises(AssertionError):
            check(raw, fit, heads)
        raw, fit, heads = example()
        fit["U"][2].fill(0)
        with self.assertRaises(AssertionError):
            check(raw, fit, heads)

    def test_tiny_sign_error(self):
        raw, fit, heads = example()
        for key in ("avgX_w", "avgX_bias"):
            heads[key] *= 1e-6
        raw["pred"][[3, 5]] *= 1e-6
        check(raw, fit, heads)
        self.assertLess(abs(raw["pred"][3, 0, 0, 0]), 5e-5)
        raw["pred"][3, 0, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            check(raw, fit, heads)

    def test_bad_measurement(self):
        raw, fit, heads = example()
        raw["change"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            check(raw, fit, heads)
