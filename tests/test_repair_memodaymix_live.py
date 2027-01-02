"""Synthetic mixed code captures and their logit-level controls."""

import unittest

import numpy as np
from rtm_repair_memodaymix_live import _WEIGHTS, checks


def _case():
    n = 8192
    rows = np.arange(n)
    selected = (rows // 64) % 4 == np.arange(3)[:, None]
    active = selected[0]
    public = {
        "h": np.zeros((n, 8), int),
        "item": np.full(n, 5),
        "sku": np.full(n, 1),
        "previous": np.where(rows % 64 == 0, -1, 2),
        "gate": np.zeros(n),
        "selected": selected,
    }
    sample = np.flatnonzero(active)[:120]
    echo = active & (rows % 4 != 3)
    reply = np.where(active, np.where(echo, 0, 1), -1)
    trust = np.where(active, np.array([0.1, 0.5, 0.7, 1.0])[rows % 4], 0.0)
    fixed = np.where(active, np.where(echo, 0.3, 1.0), 0.0)
    extra = {
        "extra": reply[None],
        "trust": trust,
        "fixed": fixed,
        "wrongTrust": trust,
        "wrongFixed": fixed,
    }
    shapes = ((48, 15), (48, 16), (48,), (48,), (32, 27), (32,), (4, 32), (4,))
    archive = {}
    weights = np.zeros((3, 3, 3, 15))
    codes = np.zeros((3, 16, n, 16), np.float32)
    logits = np.zeros((3, n, 28, 4), np.float32)
    slots = np.zeros((2, 128, 64, 4, 11), np.float32)
    slots[:, :, :, 0, 0] = 1
    slots.reshape(2, n, 4, 11)[0, active, 1, 2] = 1
    for j in range(3):
        for path, reader in enumerate(("full", "external", "direct")):
            prefix = f"s{j}_{reader}_"
            for key, shape in zip(_WEIGHTS, shapes, strict=True):
                archive[prefix + key.replace(".", "_")] = np.zeros(shape)
            archive[prefix + "encode_0_weight"][0, 2] = 1
            archive[prefix + "encode_2_weight"][0, 0] = path + 1
            weights[j, path, 0, 0] = j - path
        for path, start in enumerate((0, 8, 16, 25)):
            vector = (1 + path % 3) * active / (1 + np.exp(-1))
            codes[j, 4 * path + 1, :, 4] = vector
            codes[j, 4 * path, :, 4] = trust * vector
            codes[j, 4 * path + 3, :, 4] = fixed * vector
            two = np.zeros((n, 4), np.float32)
            two[:, 0] = 2
            always = two.copy()
            always[active] = [0, 2, 0, 0]
            mix = (1 - trust[:, None] ** 2) * two + trust[:, None] ** 2 * always
            logits[j, :, start] = mix
            logits[j, :, start + 1] = always
            logits[j, :, start + 2] = two
            if path < 3:
                logits[j, :, start + 3] = np.where(
                    (echo | (j < path))[:, None], two, always
                )
                logits[j, :, start + 4] = np.where(echo[:, None], two, always)
                logits[j, :, start + 5] = (1 - trust[:, None]) * two + trust[
                    :, None
                ] * always
                logits[j, :, start + 6] = (1 - fixed[:, None] ** 2) * two + fixed[
                    :, None
                ] ** 2 * always
                logits[j, :, start + 7] = np.where((trust >= 0.5)[:, None], always, two)
    raw = {
        "slots": slots,
        "states": np.zeros((3, 3, n, 16), np.float32),
        "codes": codes,
        "logits": logits,
        "sample": sample,
        "live": logits[:, sample][:, :, [0, 8]],
        "norm": np.ones((3, 120, 2)),
        "control": np.zeros((3, 120, 4)),
        "prefix": logits[:, :, 0].reshape(3, 128, 64, 4)[:, :, :32].copy(),
        "wrong": logits[:, :, 0].copy(),
        "restored": logits[:, :, 0].copy(),
        "restoredCode": codes[:, 0].copy(),
    }
    raw["wrong"][0, 0] = [0, 1, 0, 0]
    raw["control"][1, 0, 2] = 1
    raw["live"][2, 0, 1, 0] += 0.001
    pred = np.zeros((3, n, 36), np.int8)
    pred[..., :25] = logits[:, :, :25].argmax(-1)
    pred[..., 33:] = logits[:, :, 25:].argmax(-1)
    return public, raw, pred, archive, weights, extra


class MixLiveTest(unittest.TestCase):
    def test_four_paths_and_counters(self):
        result = checks(*_case())
        self.assertEqual(result.shape, (3, 13))
        np.testing.assert_array_equal(
            result[:, 8:], [[0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]]
        )
        self.assertTrue((result[:, 5:8] < 1e-6).all())
        self.assertAlmostEqual(result[2, 1], 0.001, places=6)

    def test_restore_exactness_and_code_replay(self):
        args = _case()
        raw = args[1]
        for key, idx, error in (
            ("restoredCode", (0, 0, 0), 1e-8),
            ("codes", (0, 15, 0, 3), 0.006),
            ("states", (0, 1, 33, 2), 0.004),
            ("prefix", (0, 0, 1, 0), 0.004),
            ("live", (0, 0, 0, 1), 0.004),
        ):
            x = raw[key]
            initial = x[idx]
            x[idx] += error
            with self.assertRaises(AssertionError):
                checks(*args)
            x[idx] = initial

    def test_control_logits_and_unselected_invariance(self):
        args = _case()
        raw = args[1]
        for arm in (3, 4, 5, 7, 11, 15, 20):
            raw["logits"][0, 1, arm, 3] = 0.01
            with self.assertRaises(AssertionError):
                checks(*args)
            raw["logits"][0, 1, arm, 3] = 0
        raw["slots"][0, 1, 0, 1, 2] = 1e-7
        with self.assertRaises(AssertionError):
            checks(*args)

    def test_invalid_mask_and_freeze(self):
        args = _case()
        pred = args[2]
        for arm in (0, 24, 25, 33, 35):
            pred[2, 0, arm] ^= 1
            with self.assertRaises(AssertionError):
                checks(*args)
            pred[2, 0, arm] ^= 1
        args[-1]["extra"][0, 65] = 1
        with self.assertRaises(ValueError):
            checks(*args)


if __name__ == "__main__":
    unittest.main()
