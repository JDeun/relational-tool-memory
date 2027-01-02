"""Toy cross-panel fit, intervention and orientation fallback tests."""

import unittest

import numpy as np
from rtm_repair_memodaydory_witness import (
    audit_fit,
    count,
    design,
    labels,
    policies,
    predict,
    route,
)
from rtm_repair_memodaydory_witness_check import verify


class Witness(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.yes = rng.random((32, 2)) > 0.5
        x = rng.normal(size=(32, 2, 16)).astype(np.float32)
        self.rows = design(x)
        self.train = tuple(a[:24] for a in self.rows)
        self.test = tuple(a[24:] for a in self.rows)
        self.groups = np.arange(24) // 4

    def test_fold(self):
        result, alt, weights = predict(
            self.train, self.yes[:24], self.test, self.groups
        )
        for f, values, q, score, modified, w in zip(
            self.train,
            labels(self.yes[:24]),
            self.test,
            result,
            alt,
            weights,
            strict=True,
        ):
            audit_fit(f, values, q, w, score)
            self.assertFalse(np.array_equal(score, modified))
            bad = w.copy()
            bad[0] += 0.01
            with self.assertRaises(ArithmeticError):
                audit_fit(f, values, q, bad, score)
        self.yes[24:] = ~self.yes[24:]
        again = predict(self.train, self.yes[:24], self.test, self.groups)[0]
        for a, b in zip(result, again, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_countercheck(self):
        z = np.array([0.25, 0.75, -0.25, -0.7])
        probe = np.array([[2, 1], [3, -1], [-1, 1], [4, 1]], np.float32)
        orientation = np.array([[0.25, -0.25], [-0.8, 0.7], [0.5, 0.7], [0.7, 0.23]])
        expected = np.array([[0, 0, -1, 0], [-1, 0, -1, 0], [0, -1, -1, -1]], np.int8)
        np.testing.assert_equal(route(z, orientation, probe), expected)
        full = np.tile(probe, (2, 1, 1))
        raw = policies(z, orientation, probe, full, np.full((1, 8), 10))
        self.assertTrue(
            verify(
                z, orientation, probe, full, raw["chosen"], raw["pred"], self.yes[:4]
            )
        )
        self.assertEqual(raw["budget"][:, 0, 1].tolist(), [5, 6, 7])

    def test_randomized(self):
        g = np.random.default_rng(56)
        z = g.normal(size=32)
        o = g.normal(size=(32, 2))
        p = g.normal(size=(32, 2)).astype(np.float32)
        f = g.normal(size=(2, 32, 2)).astype(np.float32)
        raw = policies(z, o, p, f, np.full((8, 8), 12))
        chosen, pred = raw["chosen"], raw["pred"]
        self.assertTrue(verify(z, o, p, f, chosen, pred, self.yes))
        for mask in (np.ones(32, bool), np.arange(32) < 15, np.zeros(32, bool)):
            r = count(self.yes, f, pred, chosen, z, mask)
            hits = np.array(r["hits"])
            np.testing.assert_equal(
                hits - hits[:, :1], np.array(r["fixed"]) - np.array(r["lost"])
            )
            actual = np.array(r["incorrectAnchorWhenRelationRight"])
            amount = actual * 2 + np.array(r["incorrectRelation"])
            observed = (
                ((pred != self.yes) & (chosen[None, :, :, None] >= 0))[:, :, mask]
            ).sum(axis=(2, 3))
            np.testing.assert_equal(amount, observed)

    def test_reject(self):
        with self.assertRaises(ValueError):
            route(np.ones(4), np.full((4, 2), np.nan), np.ones((4, 2), np.float32))
        with self.assertRaises(ValueError):
            predict(self.train, self.yes[:24], self.test, self.groups[:10])
