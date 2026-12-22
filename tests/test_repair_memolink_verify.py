"""Synthetic checks for R7610. No panel, saved decisions or model are needed."""

import unittest

import numpy as np
import rtm_repair_memolink_verify as v


def panel():
    x = np.repeat(np.eye(64).reshape(32, 1, 2, 64), 3, axis=1)
    rows = np.array(
        [["(1,)", "2", "3"], ["(4,)", "5", "6"], ["(7,)", "8", "9"]], dtype="U32"
    )
    return {"testPhi": x, "runs": np.tile(rows, (32, 1, 1))}


class TestLinkVerify(unittest.TestCase):
    def test_manual_decisions_and_score(self):
        d = panel()
        normal = np.indices((32, 32, 2))
        good = normal[0] == normal[1]
        f = np.where(good[..., None], [1.0, 1, 1, 1, 1, 1, 1], [0.0, 0, 0, 1, 0, 0, 1])
        allow = np.repeat(good[..., None], 5, axis=3)
        allow[..., 1] = True
        z = {"features": f, "allow": allow}
        y = {
            "valid": np.ones(5),
            "reject": np.array([1.0, 0, 1, 1, 1]),
            "matched": np.array([1.0, 0, 1, 1, 1]),
            "balanced": np.array([1.0, 0.5, 1, 1, 1]),
            "passed": False,
        }
        self.assertFalse(v.verify(d, d, {}, z, y)["passed"])
        z["allow"][0, 1, 1, 0] = True
        with self.assertRaises(AssertionError):
            v.verify(d, d, {}, z, y)
        z["allow"][0, 1, 1, 0] = False
        with self.assertRaises(AssertionError):
            v.verify(d, d, {}, z, {**y, "passed": True})

    def test_mixed_records_and_invariance(self):
        d = panel()
        x = d["testPhi"]
        x[0, 1, 0] = x[0, 2, 1]
        x[1, 0, 1, :] = 0.6 * x[0, 2, 0] + 0.8 * x[0, 2, 1]
        x[1, 1, 1, :] = x[0, 2, 0]
        f = v.features(d)
        np.testing.assert_array_equal(f[0, 0, 0], [1, 1, 0, 0, 1, 1, 1])
        np.testing.assert_allclose(f[0, 1, 1], [0.8, 1, 0.6, 0.6, 0.2, 1, 1])
        x[:, 2] = x[:, 2, ::-1].copy()
        x[:, :2] = x[:, 1::-1].copy()
        d["runs"][:, 2, 1:] = d["runs"][:, 2, 2:0:-1].copy()
        d["runs"][:, :2] = d["runs"][:, 1::-1].copy()
        np.testing.assert_array_equal(v.features(d), f)

    def test_top_level_types_only(self):
        d = panel()
        r = d["runs"]
        r[0, 0, 0], r[0, 1, 0], r[0, 2, 0] = "([1],)", "(['a'],)", "([],)"
        r[1, 1, 0] = "(True,)"
        r[2, 0, 2] = "3.0"
        r[3, 2, 2] = "False"
        types = v.features(d)[..., 6]
        np.testing.assert_array_equal(types[0, 0], [1, 1])
        np.testing.assert_array_equal(types[1, 1], [0, 0])
        np.testing.assert_array_equal(types[2, 2], [1, 0])
        np.testing.assert_array_equal(types[3, 3], [0, 0])

    def test_constant_channels_and_fourth_lowest(self):
        train = panel()
        x = train["testPhi"]
        # The first three diagonal scores fall below the tied remaining 61.
        x[0, :2] = x[4, :2]
        x[1, :2, 0] = x[5, :2, 0]
        z = v.decisions(train, train)
        for method in (2, 3, 4):
            self.assertEqual(np.trace(z["allow"][..., method]).sum(), 61)
        constant = np.ones((32, 32, 2, 7))
        fit, pred = v._ridge(constant, constant * 2)
        np.testing.assert_array_equal(fit, 0)
        np.testing.assert_array_equal(pred, 0)

    def test_minimum_matched_and_rejection(self):
        features = np.zeros((32, 32, 2, 7))
        allowed = np.ones((32, 32, 2, 5), bool)
        allowed[..., 0] = np.eye(32, dtype=bool)[..., None]
        z = {"allow": allowed, "features": features}
        self.assertFalse(v.recount(z)["passed"])
        features[0, 1:17, :, 6] = 1
        allowed[0, 1:5, :, 0] = True
        self.assertEqual(v.recount(z)["matched"][0], 0.75)
        self.assertTrue(v.recount(z)["passed"])
        features[0, 1, 0, 6] = 0
        self.assertFalse(v.recount(z)["passed"])
        features[0, 1, 0, 6] = 1
        allowed[0, 5, 0, 0] = True
        self.assertFalse(v.recount(z)["passed"])

    def test_independent_lstsq_agrees_on_novel_vectors(self):
        import rtm_repair_memolink_policy as p

        rng = np.random.default_rng(7610)
        train, test = panel(), panel()
        for d in (train, test):
            x = rng.normal(size=(32, 3, 2, 18))
            d["testPhi"] = x / np.linalg.norm(x, axis=-1, keepdims=True)
            d["runs"][rng.random(size=32) > 0.5, :, 0] = "('test',)"
        frozen = p.predict(p.features(train), p.features(test))
        fresh = v.decisions(train, test)
        np.testing.assert_allclose(
            fresh["features"], frozen["features"], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(fresh["allow"], frozen["allow"])
