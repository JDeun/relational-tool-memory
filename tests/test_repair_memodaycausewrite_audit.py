"""Synthetic checks of direction, context, neutral hooks and bilingual routing."""

import unittest

import numpy as np
from rtm_repair_memodaycausewrite_audit import check


def example():
    rng = np.random.default_rng(9617)
    width = 9

    def sample(*shape):
        return rng.normal(0, 0.4, shape).astype(np.float32)

    fit = {k: sample(3, 3, width, 4) for k in "ABC"} | {
        k: sample(3, 3, 4, width) for k in "VU"
    }
    heads = {}
    for key in ("avgX", "avgZ"):
        heads[key + "_loc"] = sample(2, width).astype(float)
        heads[key + "_sd"] = np.abs(sample(2, width).astype(float)) + 0.5
        heads[key + "_w"] = sample(2, width).astype(float)
        heads[key + "_bias"] = sample(2).astype(float)

    def param(name, what):
        return heads[name + "_" + what][np.arange(64) % 2, None]

    def project(key, value):
        f = (value - param(key, "loc")) / param(key, "sd")
        return (f * param(key, "w")).sum(-1) + param(key, "bias")

    x, z = sample(2, 64, 4, width), sample(2, 64, 4, width)
    moved = sample(3, 4, 3, 64, 4, width)
    moved[:, :, 1] = z.mean(0)
    moved[:, 1:, 1] += np.float32(0.0001)
    mx, mz = x.mean(0, dtype=float), z.mean(0, dtype=float)
    dx, dz = x[0] - mx, z[0] - mz
    sx, sz = param("avgX", "sd"), param("avgZ", "sd")
    c = (mx - param("avgX", "loc")) / sx
    s = np.array([-1, 0, 1]).reshape(3, 1, 1, 1)
    changes, scores = [], []
    for i in range(3):
        extras = []
        for j in range(3):
            gate = 2 / (1 + np.exp(-(c @ fit["B"][i, j])))
            r = np.tanh((dx / sx) @ fit["A"][i, j]) * gate
            odd = r @ fit["V"][i, j]
            even = np.tanh(c @ fit["C"][i, j]) @ fit["U"][i, j]
            extras.append(np.stack((even - odd, np.zeros_like(odd), even + odd)))
        shift = s * dx + sx * extras[0]
        changes.append(shift)
        scores.append(
            np.stack(
                [
                    project("avgZ", moved[i, 0]),
                    project("avgZ", moved[i, 1]),
                    project("avgZ", mz + 0 * s),
                    project("avgX", mx + s * dx + sx * extras[1]),
                    project("avgZ", mz + s * dz + sz * extras[2]),
                    project("avgX", mx + s * dx),
                    project("avgZ", mz + s * dz),
                    project("avgZ", mz + shift),
                    project("avgZ", moved[i, 2]),
                    project("avgZ", moved[i, 3]),
                ]
            )
        )
    raw = {
        "x": x,
        "z": z,
        "moved": moved,
        "change": np.array(changes, np.float32),
        "pred": np.array(scores, np.float32).reshape(3, 10, 3, 16, 16),
    }
    return raw, fit, heads


class CauseAudit(unittest.TestCase):
    def test_replay(self):
        errors = check(*example())
        self.assertEqual(errors.shape, (3, 10))
        self.assertEqual(errors.dtype, np.float64)
        self.assertLess(errors.max(), 1e-5)

    def test_wrong_bank_or_component(self):
        for key, bank, learner in (("A", 0, 0), ("C", 1, 1), ("U", 2, 2)):
            raw, fit, heads = example()
            fit[key][bank, learner].fill(0)
            with self.assertRaises(AssertionError):
                check(raw, fit, heads)

    def test_neutral_identity_and_write_tolerance(self):
        for key, index, step in (
            ("change", (1, 1, 1, 0, 0), 1e-6),
            ("change", (2, 2, 1, 1, 1), 0.002),
            ("moved", (0, 0, 1, 2, 0, 2), 1e-6),
            ("moved", (2, 3, 1, 2, 0, 2), 0.002),
        ):
            raw, fit, heads = example()
            raw[key][index] += step
            with self.assertRaises(AssertionError):
                check(raw, fit, heads)

    def test_score_sign(self):
        raw, fit, heads = example()
        for key in ("avgX_w", "avgX_bias"):
            heads[key] *= 1e-6
        raw["pred"][:, [3, 5]] *= 1e-6
        check(raw, fit, heads)
        raw["pred"][1, 3, 0, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            check(raw, fit, heads)

    def test_malformed(self):
        raw, fit, heads = example()
        fit["C"][1, 1, 2, 3] = np.inf
        with self.assertRaises(ValueError):
            check(raw, fit, heads)
        raw, fit, heads = example()
        raw["moved"] = raw["moved"][:, :3]
        with self.assertRaises(ValueError):
            check(raw, fit, heads)
