"""Synthetic exact-feature aliases for R7881."""

import unittest

import numpy as np
import rtm_repair_memorevisealias_verify as verifier


def _reference(d, z):
    train = {tuple(r.flat) for r in d["trainKey"]}
    groups = {}
    index = []
    target = []
    seen = []
    votes = []
    for i, j, t, s in np.ndindex(64, 2, 2, 2):
        key = tuple(d["testKey"][i, j, t, t, s].flat)
        group = groups.setdefault(key, len(groups))
        index.append(group)
        seen.append(key in train)
        votes.append(z["vote"][:, i, j, t, t] * (-1) ** s)
        target.append(t ^ s)
    v = np.stack(votes, axis=1)
    x = {"index": np.array(index), "overlap": np.array(seen), "vote": v}
    counts = np.zeros((len(groups), 2), int)
    for k, t in zip(index, target, strict=True):
        counts[k, t] += 1
    masks = np.zeros((5, 512), bool)
    split = np.zeros((2, len(groups), 15), bool)
    ceiling = np.zeros(5, int)
    for k, row in enumerate(counts):
        ids = np.flatnonzero(x["index"] == k)
        collides = bool(row[0] and row[1])
        known = seen[ids[0]]
        use = np.array([True, known, not known, collides, not collides])
        masks[:, ids] = use[:, None]
        ceiling += use * max(row)
        split[:, k] = (v[:, ids] != v[:, ids[:1]]).any(1)
    points = np.zeros((2, 5, 15))
    for i, t in enumerate(target):
        hit = (v[:, i] == (-1) ** t) + 0.5 * (v[:, i] == 0)
        points[:, masks[:, i]] += hit[:, None, :]
    return x, {
        "counts": counts,
        "masks": masks,
        "totals": masks.sum(1),
        "points": points,
        "ceiling": ceiling,
        "split": split,
    }


def _data():
    rng = np.random.default_rng(7881)
    d = {
        "trainKey": np.zeros((1024, 3, 19)),
        "testKey": rng.normal(size=(64, 2, 2, 2, 2, 3, 19)),
    }
    z = {"vote": rng.integers(-1, 2, size=(2, 64, 2, 2, 2, 15), dtype=np.int8)}
    z["vote"][..., 5] = 0
    z["vote"][..., 0] = 1 - 2 * np.arange(2)[:, None]
    return d, z


class TestReviseAlias(unittest.TestCase):
    def test_first_seen_and_exact_match(self):
        d, z = _data()
        key = d["testKey"]
        for t in range(2):
            key[:20, :, t, t] = 0
            key[:20, :, t, t, 1] = -0.0
        key[0, 0, 1, 1, 0, 0, 0] = np.nextafter(0.0, 1.0)
        key[0, 0, 1, 1, 1, 0, 0] = np.nextafter(0.0, -1.0)
        d["trainKey"][0] = key[27, 0, 1, 1, 1]
        x, y = _reference(d, z)
        out = verifier.verify(d, z, x, y)
        np.testing.assert_array_equal(x["index"][:5], [0, 0, 1, 2, 0])
        np.testing.assert_array_equal(out["counts"][0], [79, 79])
        np.testing.assert_array_equal(out["totals"], [512, 159, 353, 158, 354])
        np.testing.assert_array_equal(out["ceiling"], [433, 80, 353, 79, 354])
        self.assertTrue(out["split"][:, 0, 0].all())
        self.assertFalse(out["split"][:, :, 5].any())
        np.testing.assert_array_equal(out["points"][:, 0, 5], 256)

    def test_empty_slices(self):
        d, z = _data()
        x, y = _reference(d, z)
        out = verifier.verify(d, z, x, y)
        np.testing.assert_array_equal(out["totals"], [512, 0, 512, 0, 512])
        np.testing.assert_array_equal(out["points"][:, [1, 3]], 0)
        d["testKey"].fill(0)
        out = verifier.verify(d, z, *_reference(d, z))
        np.testing.assert_array_equal(out["ceiling"], [256, 256, 0, 256, 0])
        np.testing.assert_array_equal(out["points"][:, 0, 0], 512)

    def test_corruption(self):
        d, z = _data()
        x, y = _reference(d, z)
        x["vote"][0, 0, 5] = 1
        with self.assertRaisesRegex(AssertionError, "vote"):
            verifier.verify(d, z, x, y)
        x["vote"][0, 0, 5] = 0
        y["split"][0, 0, 5] = True
        with self.assertRaisesRegex(AssertionError, "split"):
            verifier.verify(d, z, x, y)
        d["trainKey"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Malformed"):
            verifier.verify(d, z, x, y)
