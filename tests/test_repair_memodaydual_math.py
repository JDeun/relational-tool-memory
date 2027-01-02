import unittest

import numpy as np
from rtm_repair_memodaydual_math import check


def fixture():
    rng = np.random.default_rng(42)

    def draw(*shape):
        return rng.normal(size=shape).astype(np.float32)

    names = np.repeat([f"prompt{i}" for i in range(192)], 2)
    opposite = names[np.arange(384) ^ 2]
    public = {
        "trainMarked": names[:128],
        "marked": names[128:],
        "trainOpposite": opposite[:128],
        "opposite": opposite[128:],
    }
    day = np.arange(32) % 8
    test = np.column_stack((day, (day + 1) % 8))
    wrong = np.column_stack((day, (day + 3) % 8))
    orders = {"test": test, "wrong": wrong, "restored": test.copy()}
    raw = {}
    for key in ("h", "final"):
        a = draw(192, 16).repeat(2, axis=0)
        a[:128] *= 10
        raw["marked_" + key] = a
        raw[key] = a - a[np.arange(384) ^ 2]
    x = raw["h"][128:] - raw["h"][:128].mean(0)
    x *= 4 / np.linalg.norm(x, axis=1, keepdims=True)
    scale = np.linalg.norm(raw["marked_h"][128:], axis=1)[:, None, None] / 4
    raw["dual_direction"] = np.empty((3, 3, 256, 8), dtype=np.float32)
    raw["dual_sampleSlots"] = np.empty((3, 2, 120, 16), dtype=np.float32)
    raw["dual_wrongNorm"] = np.empty((3, 256, 32, 1), dtype=np.float32)
    raw["dual_restoredNorm"] = np.zeros_like(raw["dual_wrongNorm"])
    raw["dual_logits"] = draw(3, 3, 256, 32, 8)
    raw["dual_restored"] = raw["dual_logits"][:, 0].copy()
    raw["dual_general"] = np.zeros((3, 120, 4))
    raw["dual_general"][..., 1:] = [1.5, 11, 2]
    for seed in range(3):
        for k, path in enumerate(("internal", "external", "direct")):
            key = f"j{seed}_{path}_project_weight"
            w = draw(8, 16) / 4
            if path == "direct":
                w[:] = w[0]
            raw[key] = w
            raw["dual_direction"][seed, k] = np.tanh(x @ w.T)
        e = raw[f"j{seed}_internal_E"] = draw(8, 16)
        d = raw[f"j{seed}_internal_D"] = draw(8, 16)
        t = raw["dual_direction"][seed, 0, :, None, :].repeat(2, axis=-1)
        left = (e[test[:, 0]] + t * d[test[:, 0]]) / 2
        right = (e[test[:, 1]] - t * d[test[:, 1]]) / 2
        corrupted = (e[wrong[:, 1]] - t * d[wrong[:, 1]]) / 2
        diff = scale * (left + right) - scale * (left + corrupted)
        raw["dual_wrongNorm"][seed] = np.linalg.norm(diff, axis=-1, keepdims=True)
        for j in range(120):
            raw["dual_sampleSlots"][seed, :, j] = [
                a[j * 256 // 120, j % 32] for a in (left, right)
            ]
    return raw, orders, public


class TestDualMath(unittest.TestCase):
    def test_explicit_write_differences(self):
        stats = check(*fixture())
        ranks = stats.pop("dualProjectionEffectiveRank")
        np.testing.assert_allclose(ranks[:, 2], 1)
        self.assertTrue((ranks[:, :2] > 1).all())
        for value in stats.values():
            self.assertLess(value.max(), 1e-4)

    def test_reject_changed_capture(self):
        raw, orders, public = fixture()
        for key, index, amount in (
            ("marked_h", (1, 3), 0.1),
            ("final", (287, 15), 0.1),
            ("j2_internal_E", (3, 8), 1),
            ("dual_direction", (2, 2, 255, 7), 0.01),
            ("dual_sampleSlots", (0, 1, 119, 3), 0.01),
            ("dual_wrongNorm", (1, 255, 31, 0), 0.01),
            ("dual_restoredNorm", (0, 2, 7, 0), 1e-9),
            ("dual_restored", (1, 4, 6, 7), 1e-4),
            ("dual_general", (0, 1, 0), 0.01),
        ):
            with self.subTest(key=key):
                copy = raw[key].copy()
                copy[index] += amount
                with self.assertRaises((AssertionError, ValueError)):
                    check({**raw, key: copy}, orders, public)

    def test_reject_mispaired_inputs(self):
        raw, orders, public = fixture()
        orders["wrong"][12, 0] ^= 2
        with self.assertRaises(AssertionError):
            check(raw, orders, public)
        orders["wrong"][12, 0] ^= 2
        public["opposite"][0] = public["trainMarked"][0]
        with self.assertRaises(ValueError):
            check(raw, orders, public)
