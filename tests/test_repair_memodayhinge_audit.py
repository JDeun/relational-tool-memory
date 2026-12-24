"""Independent synthetic endpoint and sampled-score tests for radius changes."""

import unittest

import numpy as np
from rtm_repair_memodayhinge_audit import check
from test_repair_memodaycausewrite_audit import example as writer


def example():
    src, train, head = writer()
    raw = {k: src[k].reshape(2, 16, 16, -1) for k in ("x", "z")}
    prob = raw["prob"] = np.random.default_rng(427).random((16, 16))
    prob[0, 0] = 0.5
    lang = np.tile(np.repeat([0, 1], 4), 2)
    params = {k: val[lang] for k, val in head.items()}
    sx = params["avgX_sd"]
    x, z = (raw[k].astype(float) for k in ("x", "z"))
    mean = x.mean(0)
    delta = x[0] - mean
    ctx = (mean - params["avgX_loc"]) / sx

    def read(state):
        norm = (state - params["avgZ_loc"]) / params["avgZ_sd"]
        return (norm * params["avgZ_w"]).sum(-1) + params["avgZ_bias"]

    raw["grid"] = np.empty((4, 3, 9, 16, 16), np.float32)
    raw["shift"] = np.empty((4, *x.shape), np.float32)
    raw["moved"] = np.empty((4, *mean.shape), np.float32)
    for bank in range(3):
        a, b, c, v, u = [train[k][bank, 0] for k in "ABCVU"]
        odd = (np.tanh(delta / sx @ a) * (2 / (1 + np.exp(-(ctx @ b))))) @ v
        even = np.tanh(ctx @ c) @ u
        for tick, s in enumerate(np.linspace(-2, 2, 9)):
            signed = (prob[..., None] >= 0.5) * s
            center = mean + signed * delta + sx * (signed * odd + even)
            for r, radius in enumerate((0, 0.5, 1, 2)):
                endpoints = center + radius * (x - mean) if s else x
                shift = endpoints - x
                measured = (z + np.tanh(shift)).mean(0)
                raw["grid"][r, bank, tick] = read(measured)
                for i in range(bank, 16, 3):
                    if (tick - 3 * bank - r) % 9 == i % 9:
                        raw["shift"][r, :, i] = shift[:, i]
                        raw["moved"][r, i] = measured[i]
    raw["live"] = read(raw["moved"]).astype(np.float32)
    return raw, train, head


class HingeAudit(unittest.TestCase):
    def test_complete_replay(self):
        raw, train, head = example()
        result = check(raw, train, head)
        self.assertEqual(result.shape, (4, 3))
        self.assertEqual(result.dtype, np.float64)
        self.assertLess(result.max(), 1e-5)
        for value in train.values():
            value[:, 1:] = 0
        np.testing.assert_array_equal(check(raw, train, head), result)

    def test_live_errors(self):
        raw, train, head = example()
        for key, index, step in (
            ("shift", (0, 0, 0, 0, 0), 0.002),
            ("shift", (3, 1, 6, 1, 2), 0.002),
            ("moved", (1, 4, 8, 2), 0.1),
            ("live", (2, 8, 5), 0.001),
            ("grid", (3, 2, 5, 5, 12), 0.001),
        ):
            altered = raw[key].copy()
            altered[index] += step
            with self.assertRaises(AssertionError):
                check({**raw, key: altered}, train, head)

    def test_gate_boundary_and_readout_sign(self):
        raw, train, head = example()
        raw["prob"][0, 0] -= 1e-12
        with self.assertRaises(AssertionError):
            check(raw, train, head)
        raw["prob"][0, 0] = 0.5
        head["avgZ_w"] *= 1e-6
        head["avgZ_bias"] *= 1e-6
        raw["live"] *= 1e-6
        raw["grid"] *= 1e-6
        check(raw, train, head)
        raw["grid"][0, 0, 0, 0, 0] *= -1
        with self.assertRaises(AssertionError):
            check(raw, train, head)

    def test_neutral_and_radii(self):
        raw, train, head = example()
        np.testing.assert_array_equal(raw["shift"][0, :, 1], 0)
        np.testing.assert_array_equal(raw["shift"][2, 0], raw["shift"][2, 1])
        raw["shift"] = raw["shift"][:, ::-1]
        with self.assertRaises(AssertionError):
            check(raw, train, head)

    def test_invalid(self):
        raw, train, head = example()
        for key in raw:
            malformed = raw[key].copy()
            malformed.flat[-1] = np.inf
            with self.assertRaises(ValueError):
                check({**raw, key: malformed}, train, head)
        raw["prob"] = raw["prob"].astype(np.float32)
        with self.assertRaises(ValueError):
            check(raw, train, head)
