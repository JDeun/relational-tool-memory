import unittest

import numpy as np
from rtm_repair_memotwinaudit_check import check


def _reference(success, group):
    counts = success.sum(axis=0)
    expected = np.average(counts / 128, axis=0, weights=[3, 1])

    def contrast(rates):
        return np.stack(
            (
                rates[..., 0] - rates[..., 1:4].max(axis=-1),
                rates[..., 0] - rates[..., 4:].max(axis=-1),
            ),
            axis=-1,
        )

    # Draw indices into a table of eight complete bilingual families.
    family = np.stack([success[group % 8 == k].mean(axis=0) for k in range(8)])
    draws = np.random.default_rng(834704).integers(8, size=(4096, 8))
    rates = np.average(family[draws].mean(axis=1), axis=1, weights=[3, 1])
    bounds = np.quantile(contrast(rates), [0.025, 0.975], axis=0).T
    delta = contrast(expected)
    passes = [d >= 0.02 and low > 0 for d, (low, _) in zip(delta, bounds, strict=True)]
    return {
        "counts": counts,
        "expected": expected,
        "delta": delta,
        "interval": bounds,
        "improved": passes[0],
        "internal": all(passes),
    }


class TwinAuditCheckTests(unittest.TestCase):
    def setUp(self):
        self.group = np.arange(128) % 16
        self.success = np.zeros((128, 2, 10), dtype=bool)

    def verify(self):
        z = _reference(self.success, self.group)
        result = check(self.success, self.group, {**z, "extra": "ignored"})
        self.assertEqual(set(result), set(z))
        return result

    def test_weights_and_nested_decisions(self):
        self.success[:, 0, 0] = True
        self.success[:, 1, 3] = True
        self.success[:, 0, 9] = True
        result = self.verify()
        np.testing.assert_array_equal(result["delta"], [0.5, 0])
        self.assertTrue(result["improved"])
        self.assertFalse(result["internal"])
        self.success[:, 0, 9] = False
        self.assertTrue(self.verify()["internal"])
        self.success[:, 0, 3] = True
        self.assertFalse(self.verify()["internal"])

    def test_resampled_winners_and_family_pairing(self):
        self.success[:, 0, 0] = True
        self.success[self.group % 8 < 4, :, 1] = True
        self.success[self.group % 8 >= 4, :, 2] = True
        self.success[self.group % 2 == 0, :, 4] = True
        self.success[self.group % 2 == 1, :, 9] = True
        result = self.verify()
        np.testing.assert_array_equal(result["delta"], [0.25, 0.25])
        self.assertTrue(np.all(result["interval"][:, 1] == 0.25))
        self.assertTrue(np.all(result["interval"][:, 0] < 0))
        self.assertFalse(result["improved"])

    def test_corruptions_and_malformed_panels(self):
        rng = np.random.default_rng(71)
        group = rng.permutation(self.group)
        s = rng.random(self.success.shape) < 0.6
        z = _reference(s, group)
        check(s, group, z)
        for key, value in z.items():
            bad = np.asarray(value).copy()
            if bad.dtype.kind == "b":
                bad[...] = ~bad
            else:
                bad.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(s, group, {**z, key: bad})
        with self.assertRaises(ValueError):
            check(s, group % 8, z)
        with self.assertRaises(ValueError):
            check(s.astype(int), group, z)
