"""Synthetic checks for signed relevance detection and panel isolation."""

import unittest

import numpy as np
from rtm_repair_memodayreflect_linear import fit, predict
from rtm_repair_memodayselectgain_certificate import check, margins


def example(width=7):
    rng = np.random.default_rng(9590)
    a, n = rng.standard_normal((2, 5, 2, 64, 4, width)).astype(np.float32)
    a[..., 0] = n[..., 0] = 2.0
    n[:, :, 1::2] *= 2
    y = rng.choice([-1.0, 1.0], size=(5, 64, 4))
    return a, n, y


def published(a, n, y):
    d = a[:, 0].astype(float) - a[:, 1]
    c = n[:, 0].astype(float) - n[:, 1]
    params = {}
    folds = []
    expected = []
    for name, x in (("contrast", abs(d - c)), ("plain", abs(d))):
        width = x.shape[-1]
        params.update(fit(x.reshape(-1, 4, width), y.reshape(-1, 4), name))
        expected.append(predict(x[0], params, name))
        held = []
        for i in range(len(y)):
            sub = np.delete(x, i, axis=0).reshape(-1, 4, width)
            target = np.delete(y, i, axis=0).reshape(-1, 4)
            held.append(predict(x[i], fit(sub, target, name), name))
        folds.append(np.stack(held))
    return params, np.stack(folds), np.stack(expected).reshape(2, 16, 16)


class Certificate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.n, cls.y = example()
        cls.p, cls.oof, cls.expected = published(cls.a, cls.n, cls.y)

    def test_primal_and_folded(self):
        err = check(0, self.a, self.n, self.y, self.p, self.oof)
        self.assertEqual(err.shape, (2,))
        self.assertLess(err.max(), 1e-8)
        direct = margins(self.a[0], self.n[0], self.p)
        np.testing.assert_allclose(direct, self.expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(
            direct, margins(self.a[0, ::-1], self.n[0, ::-1], self.p)
        )

    def test_corrupt_last_fold(self):
        oof = self.oof.copy()
        oof[1, -1, -1, -1] += 1e-4
        with self.assertRaises(AssertionError):
            check(1, self.a, self.n, self.y, self.p, oof)

    def test_bias_and_w(self):
        for key in ("plain_bias", "contrast_w"):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(
                    0,
                    self.a,
                    self.n,
                    self.y,
                    self.p | {key: self.p[key] + 0.1},
                    self.oof,
                )

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            check(0, self.a, self.n, self.y * 0, self.p, self.oof)
        with self.assertRaises(ValueError):
            margins(self.a[0], self.n[0].astype(float), self.p)
        with self.assertRaises(ValueError):
            margins(self.a[0], self.n[0], self.p | {"plain_sd": -self.p["plain_sd"]})
