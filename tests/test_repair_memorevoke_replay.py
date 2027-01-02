"""Verification of a synthetic guard capture, including both response branches."""

import unittest

import numpy as np
from rtm_repair_memorevoke_gate import fit
from rtm_repair_memorevoke_replay import check


def fixture():
    rng = np.random.default_rng(8188)
    labels = rng.permutation(256) % 2
    old = {"generalQuery": rng.normal(size=(120, 14)).astype(np.float32)}
    x = {}
    for part, width in (("train", 21), ("test", 20)):
        x[part + "Query"] = rng.normal(size=(256, 14)).astype(np.float32)
        x[part + "Row"] = rng.integers(2, size=256)
        x[part + "Tokens"] = rng.integers(100, size=(256, width))
        x[part + "Length"] = rng.integers(5, width - 5, size=256)
    x.update(
        base=rng.normal(size=(256, 2)).astype(np.float32),
        active=rng.normal(size=(256, 2, 2)).astype(np.float32),
        kl=rng.random((256, 2)),
        first=rng.integers(100, size=256),
        after=rng.integers(100, size=(256, 2)),
    )
    policy = fit(x["trainQuery"], labels, x["testQuery"], old["generalQuery"])
    return x, old, labels, policy


class TestRevokeReplay(unittest.TestCase):
    def test_reconstruction_is_independent_of_captured_outcomes(self):
        x, old, labels, policy = fixture()
        x["active"] *= -1
        x["base"][:] = 4
        x["kl"][:] = 0
        x["after"][:] = 9
        rebuilt = check(x, old, labels, policy)
        self.assertEqual(set(rebuilt), set(policy))
        for key in policy:
            np.testing.assert_allclose(rebuilt[key], policy[key], atol=1e-10, rtol=0)

    def test_only_prior_general_query_and_training_permissions(self):
        x, old, labels, policy = fixture()
        x["generalQuery"] = old["generalQuery"].copy()
        old["generalQuery"][4] *= -1
        with self.assertRaises(AssertionError):
            check(x, old, labels, policy)
        old["generalQuery"] = x["generalQuery"]
        with self.assertRaises(AssertionError):
            check(x, old, 1 - labels, policy)
        with self.assertRaises(ValueError):
            check(x, old, np.zeros(256, int), policy)

    def test_detect_each_tampered_field(self):
        x, old, labels, policy = fixture()
        for key in policy:
            altered = policy[key].copy()
            if key == "allow":
                altered[375, 1] ^= True
            else:
                altered.flat[0] += 0.001
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(x, old, labels, dict(policy, **{key: altered}))
        with self.assertRaises(ValueError):
            check(x, old, labels, dict(policy, direction=policy["direction"][:1]))

    def test_invalid_capture(self):
        x, old, labels, policy = fixture()
        for key, value in x.items():
            with self.subTest(field=key), self.assertRaises(ValueError):
                check(dict(x, **{key: value[:255]}), old, labels, policy)
            if value.dtype.kind == "f":
                bad = value.copy()
                bad.flat[0] = np.nan
                with self.subTest(field=key), self.assertRaises(ValueError):
                    check(dict(x, **{key: bad}), old, labels, policy)
        for key, invalid in (
            ("kl", -0.01),
            ("first", -1),
            ("testLength", 99),
            ("testRow", 2),
            ("trainTokens", -1),
            ("trainQuery", 0),
        ):
            bad = x[key].copy()
            bad[0] = invalid
            with self.subTest(field=key), self.assertRaises(ValueError):
                check(dict(x, **{key: bad}), old, labels, policy)

    def test_score_signs_exact_even_at_zero(self):
        x, old, labels, _ = fixture()
        for a in (x["trainQuery"], x["testQuery"], old["generalQuery"]):
            a[:] = 0
            a[:, 0] = 1
        policy = fit(x["trainQuery"], labels, x["testQuery"], old["generalQuery"])
        check(x, old, labels, policy)
        for axis, tiny in ((0, 1e-14), (1, -1e-14)):
            bad = policy["scores"].copy()
            bad[-1, axis] = tiny
            with self.subTest(axis=axis), self.assertRaises(AssertionError):
                check(x, old, labels, dict(policy, scores=bad))
