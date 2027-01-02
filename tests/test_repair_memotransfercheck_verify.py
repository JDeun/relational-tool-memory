"""Synthetic R7971 tests. No model files or scored tools are needed."""

import unittest
from functools import lru_cache

import numpy as np
import rtm_repair_memotransfercheck_data as src
import rtm_repair_memotransfercheck_verify as v
import test_repair_memoseparate_verify as fixture
from test_repair_memoseparatecheck_verify import _explicit


@lru_cache(maxsize=1)
def example():
    base, raw, _, ref, controls = fixture._example()
    dev = {**base, "general": np.arange(120).astype(str)}
    # Train with synthetic votes distinct from those in the transfer panel.
    dev_margins = ref["margins"].copy()
    rng = np.random.default_rng(7971)
    dev_margins[..., 0] = rng.normal(size=dev_margins.shape[:-1])
    z = {**ref, "margins": dev_margins, "vote": v._vote(dev_margins)}
    weights = src.fit_allocators(dev, z)
    d = {**dev, "weights": weights, "coef": z["coef"]}
    m = ref["margins"].copy()
    m[..., 10] = m[:, 1:2, ..., 8]
    for drop in range(3):
        keys = d["testKey"][..., 0, :, :].copy()
        keys[..., drop, :] = 0
        flat = keys.reshape(-1, 57)
        for profile, (a, b) in enumerate(d["profiles"]):
            design = np.hstack((flat, flat * (1 - 2 * a), flat * (1 - 2 * b)))
            m[:, profile, ..., 11 + drop] = (design @ d["coef"]).reshape(64, 2, 2, 2)
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i >= j + 2, 0, np.where(j >= i + 2, 2, 1))
    choice = np.ones((2, 169, 64, 2, 2, 2, 6), np.int8)
    for reader in range(3):
        a = ((1 + i) / 14)[:, None, None, None, None]
        b = ((1 + j) / 14)[:, None, None, None, None]
        if reader < 2:
            base_m = m[reader, profile, ..., 0]
            left, right = m[reader, profile, ..., 14], m[reader, profile, ..., 15]
        else:
            base_m = m[0, profile, ..., 8]
            left, right = m[0, profile, ..., 11], m[0, profile, ..., 12]
        old, new = base_m - left, base_m - right
        if reader < 2:
            choice[reader, ..., 2] = 1 + v._vote(a * abs(old) - b * abs(new))
        values = (
            1,
            a,
            b,
            abs(base_m),
            abs(old),
            abs(new),
            a * abs(old),
            b * abs(new),
            base_m * old,
            base_m * new,
            v._vote(base_m) != v._vote(left),
            v._vote(base_m) != v._vote(right),
            a * base_m * old,
            b * base_m * new,
        )
        for k, row in enumerate(weights[reader]):
            pred = sum(c * feature for c, feature in zip(row, values, strict=True))
            if reader < 2:
                choice[reader, ..., 3 * k] = 1 + v._vote(pred)
            else:
                choice[..., 4 + k] = 1 + v._vote(pred)
    x = {**ref, "margins": m, "vote": v._vote(m), "profile": profile, "choice": choice}

    def explicit(j):
        return _explicit(x["vote"], {**x, "choice": choice[..., j : j + 5]})

    groups = np.concatenate((explicit(0)[..., :5], explicit(1)[..., -2:]), -1)
    y = {
        **controls,
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "returns": d["runs"][:, :2, 1:].astype(np.int64),
    }
    return dev, z, d, *raw, x, y


class Transfer(unittest.TestCase):
    def test_replay(self):
        result = v.verify(*example())
        self.assertEqual(result["groups"].shape, (2, 16, 5, 17, 7))
        np.testing.assert_array_equal(result["preserved"], [True, False])

    def test_training_only(self):
        dev, z, d, _, _, x, _ = example()
        with self.assertRaisesRegex(AssertionError, "allocation coefficients"):
            v._fits(dev, x, d["weights"])
        corrupted = d["weights"].copy()
        corrupted[0, 1, 12] = 1e-5
        with self.assertRaisesRegex(AssertionError, "unused slopes"):
            v._fits(dev, z, corrupted)

    def test_ridge_ablation_and_live_checks(self):
        _, _, d, q, g, x, _ = example()
        changed = x["margins"].copy()
        changed[..., 11:14] = changed[..., 11:14][..., ::-1]
        with self.assertRaisesRegex(AssertionError, "margins"):
            v._decisions(d, (q, g), {**x, "margins": changed})
        with self.assertRaisesRegex(AssertionError, "live"):
            v._decisions(d, ({**q, "live": q["live"] + 0.01}, g), x)

    def test_detects_changed_route(self):
        _, _, d, _, _, x, _ = example()
        bad = x["choice"].copy()
        bad[0, 16, 0, 1, 1, 1, 3] = (bad[0, 16, 0, 1, 1, 1, 3] + 1) % 3
        with self.assertRaisesRegex(AssertionError, "choice"):
            v._routes(d, {**x, "choice": bad}, d["weights"])

    def test_rechecks_returns(self):
        *args, y = example()
        with self.assertRaisesRegex(AssertionError, "returns"):
            v.verify(*args, {**y, "returns": y["returns"] + 1})
