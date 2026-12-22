"""R7815. Synthetic integer audit and signed-output checks."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memofieldaudit_verify as v


def _inputs():
    rng = np.random.default_rng(7815)
    margins = rng.integers(-5, 6, size=(2, 64, 2, 2, 3)) / 4
    output = rng.integers(-1, 2, size=(64, 2), dtype=np.int8)
    order = np.empty((2, 64, 2, 2, 2, 3), np.int8)
    for i, q, r in np.ndindex(64, 2, 2):
        j = i - 3 if i % 4 == 3 else i + 1
        order[:, i, :, q, r] = np.sign(
            abs(margins[:, j, :, r]) - abs(margins[:, i, :, q])
        )
    return {
        "margins": margins,
        "output": output,
        "vote": np.sign(margins).astype(np.int8),
        "order": order,
    }


def _distribution(n, k, d):
    masses = [comb(n, i) * k**i * (d - k) ** (n - i) for i in range(n + 1)]
    assert sum(masses) == d**n
    return masses


def _audit(n, m, changes, quality):
    # m is the historical confidence in quarters. Integrate reliability
    # tails with exact integer frequencies and a minimum passing count.
    shifts = _distribution(n, changes, 4)
    hits = _distribution(n, quality, 20)
    result = 0
    for i, p in enumerate(shifts):
        threshold = (4 * n + max(0, n - 2 * i) * m + 7) // 8
        result += p * sum(hits[threshold:])
    return result / (80**n)


def _rates(x):
    clipped = np.minimum(abs(x["margins"]) * 4, 4).astype(int)
    lookup = np.empty((5, 2, 5, 8))
    for m, change, j in np.ndindex(5, 2, 5):
        q = 11 + 2 * j
        lookup[m, change, j] = [
            _audit(12, m, change, q),
            1.0,
            0.0,
            4 * (q - 10) >= m * (10 - 5 * change),
            sum(_distribution(12, q, 20)[10:]) / (20**12),
            _audit(12, m, change, 30 - q),
            _audit(4, m, change, q),
            _audit(48, m, change, q),
        ]
    return lookup[clipped]


def _oracle(x):
    accept = _rates(x)
    out = np.zeros((2, 64, 2, 2, 5, 3, 8, 5))
    roll = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()
    a, b = x["output"].T.astype(float)
    common = ((a + b) / 2)[:, None, None]
    contrast = ((a - b) / 2)[:, None, None]
    for i, j, q, r in np.ndindex(2, 5, 2, 2):

        def outcomes(request, i=i, j=j):
            truth = (1 - 2 * request) * (1 - i * 0.5)
            old = x["vote"][:, :, :, request] * truth
            new = (1 + 2 * j) / 10
            return (
                (1 + old) / 2,
                (1 + new) / 2,
                (1 + common * truth + contrast * old) / 2,
                (1 + common * truth + contrast * new) / 2,
            )

        lv, ln, lo, lf = outcomes(q)
        rv, rn, ro, rf = outcomes(r)
        rv, ro, rf = rv[:, roll], ro[:, roll], rf[roll]

        def add(prob, adopt, va, vb, oa, ob, i=i, j=j):
            values = out[:, :, :, i, j]
            values[..., 0] += prob * (va + vb) / 8
            values[..., 1] += prob * va * vb / 4
            values[..., 2] += prob * (oa + ob) / 8
            values[..., 3] += prob * oa * ob / 4
            values[..., 4] += prob * adopt / 4

        choose = (1 + x["order"][:, :, :, q, r, :, None]) / 2
        acc_a = accept[:, :, :, q, :, i, j]
        acc_b = accept[:, roll][:, :, :, r, :, i, j]
        for p, take, side in ((choose, acc_a, 0), (1 - choose, acc_b, 1)):
            add(
                p * (1 - take),
                0,
                lv[..., None],
                rv[..., None],
                lo[..., None],
                ro[..., None],
            )
            if side == 0:
                add(p * take, 1, ln, rv[..., None], lf[..., None], ro[..., None])
            else:
                add(p * take, 1, lv[..., None], rn, lo[..., None], rf[..., None])
    groups = out.reshape(2, 16, 4, 2, 2, 5, 3, 8, 5).mean((2, 3))
    return {"accept": accept}, {
        "groups": groups,
        "overall": groups.mean(1),
        "summary": groups.mean((1, 2, 3)),
    }


class TestFieldAuditVerify(unittest.TestCase):
    def test_joint_integer_audits_and_independent_sign_oracle(self):
        x = _inputs()
        z, y = _oracle(x)
        result = v.verify(x, z, y)
        for k in y:
            np.testing.assert_allclose(result[k], y[k], atol=1e-13, rtol=0)

    def test_exact_ties_and_reversed_history(self):
        x = _inputs()
        x["margins"][0, 0, 0, 0] = [-0.1, 0.6, 1.2]
        choice = v._accept(x["margins"])[0, 0, 0, 0]
        self.assertTrue(choice[0, 0, 0, 3])
        self.assertTrue(choice[1, 1, 1, 3])
        np.testing.assert_array_equal(choice[2, 1, :, 3], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(choice[..., 0], choice[:, :, ::-1, 5])
        for i, j in np.ndindex(2, 5):
            self.assertAlmostEqual(choice[2, i, j, 0], _audit(12, 4, i, 11 + 2 * j))

    def test_perfect_and_ambiguous_implementation_outputs(self):
        x = _inputs()
        x["output"][:] = (1, -1)
        _, y = v.reconstruct(x)
        np.testing.assert_allclose(
            y["groups"][..., :2], y["groups"][..., 2:4], atol=1e-14, rtol=0
        )
        np.testing.assert_array_equal(y["groups"][..., 1, 4], 1.0)
        np.testing.assert_array_equal(y["groups"][..., 2, 4], 0.0)
        x["output"][:] = 0
        _, y = v.reconstruct(x)
        np.testing.assert_allclose(y["groups"][..., 2], 0.5)
        np.testing.assert_allclose(y["groups"][..., 3], 0.25)

    def test_invalid_orders_and_corruption(self):
        x = _inputs()
        accept, y = v.reconstruct(x)
        z = {"accept": accept}
        with self.assertRaises(AssertionError):
            v.verify(x, z, dict(y, summary=y["summary"] + 0.002))
        accept[1, 6, 0, 0, 1, 0, 2, 1] = 0.0
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
        x["order"][0, 1, 1, 1, 0, 0] = 2
        with self.assertRaises(AssertionError):
            v.reconstruct(x)
