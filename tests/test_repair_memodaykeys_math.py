"""Compare the attention audit with synthetic explicit per-head attention."""

import unittest

import numpy as np
from rtm_repair_memodaykeys_math import check


def _capture():
    rng = np.random.default_rng(17)
    width, groups, depth, heads = 12, 2, 5, 6
    scale = 0.17
    names = np.repeat([f"policy {i}" for i in range(192)], 2)
    other = names[np.arange(384) ^ 2]
    public = {
        "trainMarked": names[:128],
        "trainOpposite": other[:128],
        "marked": names[128:],
        "opposite": other[128:],
    }
    days = np.array([rng.choice(8, 2, replace=False) for _ in range(32)])
    raw = {"scale": np.asarray(scale)}
    for name in ("h", "final"):
        a = rng.normal(size=(192, width)).repeat(2, axis=0).astype(np.float32)
        raw["marked_" + name] = a
        raw[name] = a - a[np.arange(384) ^ 2]
    x = raw["h"][128:] - raw["h"][:128].mean(0)
    x *= np.sqrt(width) / np.linalg.norm(x, axis=1, keepdims=True)
    query = rng.normal(size=(256, heads, depth)).astype(np.float32)
    query[0] = 0
    query[-1] *= 1e4
    raw["query"] = query
    raw["mass"] = np.empty((3, 3, 256, heads, 3), dtype=np.float32)
    raw["sampleKV"] = np.empty((3, 2, 120, groups, 2, depth), dtype=np.float32)
    for seed in range(3):
        for path, name in enumerate(("internal", "external", "direct")):
            prefix = f"k{seed}_{name}_"
            w = raw[prefix + "project_weight"] = rng.normal(size=(8, width)).astype(
                np.float32
            )
            u = raw[prefix + "U"] = rng.normal(size=(8, groups, depth)).astype(
                np.float32
            )
            v = raw[prefix + "V"] = rng.normal(size=(8, groups, depth)).astype(
                np.float32
            )
            k = (np.tanh(x @ w.T) @ u.reshape(8, -1)).reshape(256, groups, depth)
            k /= scale * np.sqrt(8 * depth)
            if path == 0:
                for i in range(120):
                    p = i * 256 // 120
                    for j in (0, 1):
                        raw["sampleKV"][seed, 0, i, :, j] = (-1) ** j * k[p]
                        raw["sampleKV"][seed, 1, i, :, j] = v[days[i % 32, j]]
            # Two text tokens with logits zero. Their total weight is two.
            pair = np.stack((k, -k), axis=2).repeat(heads // groups, axis=1)
            logits = np.zeros((256, heads, 4))
            logits[..., 2:] = scale * (pair * query[..., None, :]).sum(-1)
            prob = np.exp(logits - logits.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            raw["mass"][seed, path, ..., 0] = prob[..., :2].sum(-1)
            raw["mass"][seed, path, ..., 1:] = prob[..., 2:]
    return raw, {"test": days}, public


class TestAttentionAudit(unittest.TestCase):
    def test_explicit_attention(self):
        raw, orders, public = _capture()
        np.testing.assert_array_equal(raw["mass"][0, 0, 0, 0], [0.5, 0.25, 0.25])
        errors = check(raw, orders, public)
        for key, shape in (
            ("keyFeatureError", (2,)),
            ("keyMassError", (3, 3)),
            ("keySampleError", (3, 2)),
        ):
            self.assertEqual(errors[key].shape, shape)
            self.assertLess(errors[key].max(), 1e-4)

    def test_reject_mismatch(self):
        raw, orders, public = _capture()
        for key, index in (
            ("final", (24, 4)),
            ("k1_direct_project_weight", (6, 3)),
            ("k2_external_U", (4, 1, 3)),
            ("query", (42, 5, 1)),
            ("sampleKV", (1, 0, 117, 0, 1, 1)),
            ("sampleKV", (2, 1, 119, 1, 0, 2)),
        ):
            bad = raw[key].copy()
            bad[index] += 0.3
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                check({**raw, key: bad}, orders, public)
        with self.assertRaises(ValueError):
            check(raw, {"test": orders["test"][:, ::-1]}, public)

    def test_reject_invalid_heads_scale_or_mass(self):
        raw, orders, public = _capture()
        for replacement in (
            {"query": raw["query"][:, :5]},
            {"scale": np.asarray(0)},
            {"scale": np.asarray(0.25)},
            {"mass": raw["mass"][..., [0, 2, 1]]},
            {"mass": raw["mass"] * 0.5},
        ):
            with self.assertRaises(ValueError):
                check({**raw, **replacement}, orders, public)
