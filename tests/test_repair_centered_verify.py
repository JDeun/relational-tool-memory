"""Independent synthetic paired writes with empty, balanced and shifted rows."""

import unittest

import numpy as np
import rtm_repair_centered_verify as audit


def synthetic():
    rng = np.random.default_rng(680201)
    history = rng.uniform(-0.4, 0.4, (48, 2, 2, 16, 2, 2))
    history[0, 1, 0, 3] = 0
    history[7, 0, 1, 4] = [[0.4, -0.4], [-0.1, 0.1]]
    history[4, 0, 1, 7] = [[0.0, 0.0], [0.3, 0.3]]
    x, y = np.moveaxis(history.sum(-1), -1, 0)
    fallback = (x == 0) & (y == 0)
    focus = rng.normal(size=48)
    focus[0] = 0
    z = np.tanh(focus / 2)
    base, read = rng.uniform(0, 0.45, (2, 96, 2, 8))
    read[:2] = base[:2]
    read[7, 0, 0] = base[8, 1, 4] = 0
    dlog = np.log(read + 1e-12) - np.log(base + 1e-12)
    alpha = np.tanh((dlog[:, 0] - dlog[:, 1]) / 2)
    order = np.tile([0, 1], 48)
    grad = rng.normal(size=(96, 8))
    mu = (alpha * abs(grad)).sum(1) / abs(grad).sum(1)
    prior = z.repeat(2)[:, None]
    beta = prior + (1 - abs(prior)) * (alpha - mu[:, None]) / 2
    raw = rng.normal(size=(7, 2, 96, 2, 2, 16, 2))
    raw[5] = raw[0, ..., ::-1]
    raw[6] = raw[0]
    off, empty = rng.normal(size=(2, 96, 2))

    def balance(v):
        return 0.5 * (v[::2] - v[1::2])

    out = np.empty((15, 48, 2, 2, 16))
    for index, ctrl in ((5, off), (6, empty)):
        diff = ctrl[:, 0] - ctrl[:, 1]
        out[index] = balance(diff)[:, None, None, None]
    contrast = raw[..., 0] - raw[..., 1]
    out[1] = balance(contrast[1, 0])
    out[2] = balance(contrast[0, 0])
    for index, pair in zip((0, 3, 4, 7, 8, 9, 10), contrast, strict=True):
        out[index] = np.where(fallback, out[5], balance((pair[0] - pair[1]) / 2))
    for i, s in enumerate((z, np.tanh(2 * focus), np.sign(focus)), 11):
        out[i] = (x - y + s[:, None, None, None] * (x + y)) / 2
    g_sum = grad.sum(-1)[:, None, None, None]
    b_sum = (grad * beta).sum(-1)[:, None, None, None]
    c = 0.5 * (g_sum * (x - y).repeat(2, axis=0) + b_sum * (x + y).repeat(2, axis=0))
    out[14] = np.where(fallback, out[5], balance(c))
    packet = {
        "massBase": base,
        "massRead": read,
        "alpha": alpha,
        "beta": beta,
        "off": off,
        "empty": empty,
        "derivative": grad,
        "live": np.zeros((4, 3, 2)),
        "margin": out,
        "logits": raw,
        "orthogonality": np.zeros(96),
        "relationRatio": 0.05 * abs(np.tanh(2 * focus.repeat(2))),
        "valueRatio": np.full((96, 8), 0.05),
    }
    return history, focus, order, packet, off.copy()


class TestCenteredVerify(unittest.TestCase):
    def test_replay(self):
        stats = audit.verify(*synthetic())
        self.assertTrue(stats["passed"])
        self.assertTrue(stats["restored"])
        self.assertEqual(stats["changed"], 48 * 2 * 2 * 16 - 2)
        self.assertEqual(stats["fallback"], 2)
        for key in ("alphaError", "betaError", "weightedError", "marginError"):
            self.assertLess(np.max(stats[key]), 1e-12)

    def test_budget_and_replies(self):
        s = np.tile([0, -1, 1, -1], (2, 2, 2, 16, 180))
        r = s.copy()
        np.testing.assert_array_equal(audit.counts(s, r), np.full((2, 2, 2, 16), 360))
        r[0, 1, 1, 5, 1] = 1
        with self.assertRaises(ValueError):
            audit.counts(s, r)
        s[0, 1, 1, 5, 1] = 0
        with self.assertRaises(ValueError):
            audit.counts(s, r)

    def test_baseline_fallback_and_all_margins(self):
        for i in range(15):
            with self.subTest(arm=i):
                batch = synthetic()
                batch[3]["margin"][i, 7, 0, 1, 4] += 0.01
                with self.assertRaises(ValueError):
                    audit.verify(*batch)
        batch = synthetic()
        batch[4][0, 0] += 0.01
        with self.assertRaises(ValueError):
            audit.verify(*batch)

    def test_canceled_common_shift_and_restoration(self):
        batch = synthetic()
        a = batch[3]
        a["logits"][3, :, 0, ..., 0] += 1.0
        self.assertTrue(audit.verify(*batch)["restored"])
        a["logits"][6, :, 0, ..., 0] += 1.0
        with self.assertRaises(AssertionError):
            audit.verify(*batch)

    def test_invalid_weight_or_replay(self):
        for key in (
            "beta",
            "alpha",
            "live",
            "relationRatio",
            "valueRatio",
            "orthogonality",
        ):
            with self.subTest(key=key):
                batch = synthetic()
                batch[3][key].flat[0] += 0.01
                with self.assertRaises(ValueError):
                    audit.verify(*batch)
        batch = synthetic()
        batch[3]["derivative"][2] = 0
        with self.assertRaises(ValueError):
            audit.verify(*batch)
