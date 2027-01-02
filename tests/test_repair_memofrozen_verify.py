"""Synthetic-only checks of raw displays, gate abstention and grouped inference."""

import unittest
from itertools import product

import numpy as np
import rtm_repair_memofrozen_verify as verify


def fixture():
    headers = np.empty((32, 2, 2, 2), dtype="U40")
    for lang, roles in enumerate((("function", "printed slip"), ("함수", "전표"))):
        for owner in (0, 1):
            headers[:, lang, owner, :] = [
                f'{roles[j ^ owner]} ["{name}"]'
                for j, name in enumerate(("Noma", "Faro"))
            ]
    phi = np.tile(np.eye(2), (32, 3, 1, 1))
    new = phi.copy()
    new[:, 2] = phi[:, 2, ::-1]
    d = {
        "slope": np.array([[1.0, 1.0], [0.0, 0.0]]),
        "styles": np.arange(32) % 16,
        "aliases": np.tile(["Noma", "Faro"], (32, 1)),
        "headers": headers,
        "oldPhi": phi,
        "testPhi": new,
    }
    # Easy requests in the first half, misleading but weak in the second.
    name = np.zeros((32, 2, 2, 2, 2))
    name[:16, ..., 1, 1] = [1, -1]
    name[16:, ..., 0, 1] = [0.25, -0.25]
    logits = np.zeros((13, 2, 1024, 2), dtype=np.float32)
    for j, direction in enumerate([0, 1, -1, 0, -1, -1, 0, 1, -1, 0, 1]):
        logits[j, :, 1::2, 1] = np.array([[direction], [-direction]])
    raw = [{"name": name.copy(), "logits": logits.copy()} for _ in range(2)]
    return d, raw


class MemoFrozenVerify(unittest.TestCase):
    def test_routes_votes_and_recount(self):
        d, raw = fixture()
        z = verify.decisions(d, raw)
        np.testing.assert_array_equal(z["use"][0, 0, 0], np.eye(2, dtype=bool))
        np.testing.assert_array_equal(z["follow"][0, -1, 0], ~np.eye(2, dtype=bool))
        self.assertFalse(z["use"][1].any())
        np.testing.assert_array_equal(
            z["votes"][0, 0, 0, 0, 0, 1, 0],
            [1, 0, -1, 0, -1, -1, 1, -1, 1, 1, -1, 0, 1, -1, 0, 1],
        )
        np.testing.assert_array_equal(z["votes"][0, 0, 0, 0, 1, 1, 0], -1)
        np.testing.assert_array_equal(z["votes"][1, :, :, :, :, 0], 1)
        y = verify.recount(z)
        np.testing.assert_array_equal(y["accuracy"][0, 0], [0.875, 0.75, 0.75, 0.75])
        np.testing.assert_array_equal(y["counts"], [[32, 32], [0, 0]])
        np.testing.assert_array_equal(y["correctCount"], y["counts"])
        np.testing.assert_allclose(y["predictedCount"][0], 32 / (1 + np.exp(-1)))
        np.testing.assert_array_equal(y["pointsOverCopy"][0], [[64, -64, -64]] * 2)
        np.testing.assert_array_equal(
            y["function"][:, :6], [[1, 0.5, 0, 0.5, 0, 0]] * 2
        )
        np.testing.assert_array_equal(y["valid"], [[1, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(
            y["gains"][0], [0.125, 0.25, 0.125, 0.25, 0.25, 0.125]
        )
        np.testing.assert_array_equal(y["p"][0], 2 / 65536)
        np.testing.assert_array_equal(y["adjusted"][0], 24 / 65536)
        np.testing.assert_array_equal(y["passed"][0], True)
        np.testing.assert_array_equal(y["passed"][1], False)
        verify.verify(d, raw, z, y)
        with self.assertRaises(AssertionError):
            verify.verify(d, raw, z, dict(y, passed=~y["passed"]))
        with self.assertRaises(AssertionError):
            verify.verify(d, raw, dict(z, votes=-z["votes"]), y)

    def test_independent_header_and_strict_threshold(self):
        d, raw = fixture()
        d["headers"] = d["headers"][:, :, ::-1, ::-1]
        raw[0]["name"][0, 0, 0, 1, 1] = np.log(2)
        z = verify.decisions(d, raw)
        self.assertFalse(z["use"][0, 0, 0, :, 0].any())
        np.testing.assert_array_equal(z["use"][0, 0, 1], ~np.eye(2, dtype=bool))
        d["slope"][:] = 0
        y = verify.recount(verify.decisions(d, raw))
        self.assertFalse(y["counts"].any())
        np.testing.assert_array_equal(y["gains"], 0)
        np.testing.assert_array_equal(y["p"], 1)

    def test_exact_tail_and_language_condition(self):
        v = [6, -2, 1, 0, 2, 1]
        total = sum(
            abs(np.dot(v, signs)) >= abs(sum(v))
            for signs in product((-1, 1), repeat=len(v))
        )
        self.assertEqual(verify._tail(v), total / 64)
        delta = np.zeros((2, 32, 2, 6), dtype=np.int64)
        delta[0, :, 0, 0] = 2
        delta[0, :16, :, 1] = 1
        delta[1, :16, :, 1] = 2
        delta[1, 16:, :, 1] = -2
        y = verify._paired(delta)
        self.assertFalse(y["passed"].any())
        self.assertEqual(y["p"][1, 1], 1)
        self.assertEqual(y["adjusted"][0, 0], 24 / 65536)
        self.assertEqual(y["adjusted"][0, 1], 24 / 65536)

    def test_bad_captures(self):
        d, raw = fixture()
        raw[1]["logits"][1, 1, 23, 0] = np.nan
        with self.assertRaises(ValueError):
            verify.decisions(d, raw)
        d["slope"][0, 0] = -1
        with self.assertRaises(ValueError):
            verify.decisions(d, raw)
