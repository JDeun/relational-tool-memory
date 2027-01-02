"""Stand-alone checks for the direct estimator on invented binary histories."""

import unittest
from itertools import product

import numpy as np
from crew_direct import Direct


def _data():
    rng = np.random.default_rng(480301100)
    b = 112
    past = rng.integers(2, size=(b, 12, 2))
    a = rng.integers(3, size=b)
    r = past[:, -2, 1] ^ (a == 2)
    f = rng.integers(2, size=b)
    y = past[:, 0, 1] ^ r
    z = (a == 1) ^ f ^ y
    return past, a, r, f, y, z


def _enumerate(model, history):
    """Independently sum over all latent histories and outcomes."""
    joint = np.zeros((3, 2, 2, 2, 2))
    for kind, initial in product(range(3), range(2)):
        for duration in range(1, 9) if kind else (0,):
            p = model.kind[kind] * 0.5
            if kind:
                p *= model.span[kind - 1, duration - 1]
            for j, (checked, station) in enumerate(history):
                new = j >= 12 - duration and (kind == 1 or not checked)
                mismatch = (initial ^ new) != station
                p *= model.noise[checked] if mismatch else 1 - model.noise[checked]
            k = kind * 2 + initial
            for a, r, y, f, z in np.ndindex(joint.shape):
                pr = model.reply[k, a]
                py = model.first[k, a * 2 + r]
                pz = model.second[k, a * 8 + r * 4 + y * 2 + f]
                joint[a, r, y, f, z] += (
                    p
                    * (pr if r else 1 - pr)
                    * (py if y else 1 - py)
                    * (pz if z else 1 - pz)
                )

    def normalize(a):
        return a[..., 1] / a.sum(-1)

    return (
        normalize(joint.sum((2, 3, 4))),
        normalize(joint.sum((3, 4))),
        normalize(joint),
    )


class DirectTest(unittest.TestCase):
    def test_enumerate(self):
        past, *args = _data()
        model = Direct(past, *args)
        original = past[:3].copy()
        pred = model.predict(original)
        self.assertEqual([p.shape for p in pred], [(3, 3), (3, 3, 2), (3, 3, 2, 2, 2)])
        for j, history in enumerate(original):
            for result, ref in zip(pred, _enumerate(model, history), strict=True):
                np.testing.assert_allclose(result[j], ref, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(original, past[:3])

    def test_no_unseen_outcomes(self):
        past = np.zeros((1, 12, 2), dtype=int)
        zero = np.zeros(1, dtype=int)
        model = Direct(past, zero, zero, zero, zero, zero)
        r, y, z = model.predict(past)
        self.assertTrue(np.all((r > 0) & (r < 1)))
        np.testing.assert_allclose(r[:, 1:], 0.5)
        np.testing.assert_allclose(y[:, :, 1], 0.5)
        np.testing.assert_allclose(z[:, :, :, :, 1], 0.5)
        self.assertAlmostEqual(model.kind.sum(), 1)
        np.testing.assert_allclose(model.span.sum(1), 1)

    def test_station_and_record_order(self):
        past, a, r, f, y, z = _data()
        one = Direct(past, a, r, f, y, z)
        rev = np.arange(len(a))[::-1]
        other = past[rev].copy()
        other[:, :, 1] = 1 - other[:, :, 1]
        two = Direct(other, a[rev], r[rev], f[rev], y[rev], z[rev])
        for left, right in zip(
            one.predict(past), two.predict(other[::-1]), strict=True
        ):
            np.testing.assert_allclose(left, right, rtol=0, atol=1e-12)

    def test_future_conditioning(self):
        past, a, r, f, y, z = _data()
        model = Direct(past, a, r, f, y, z)
        model.reply[:] = 0.5
        model.first[:] = 0.6
        model.second[:] = np.tile([0.18, 0.82], 12)
        pr, py, pz = model.predict(past[:7])
        np.testing.assert_allclose(pr, 0.5)
        np.testing.assert_allclose(py, 0.6)
        np.testing.assert_allclose(pz[..., 0], 0.18)
        np.testing.assert_allclose(pz[..., 1], 0.82)

    def test_bad_input(self):
        past, a, *rest = _data()
        for invalid in (past[:, :-1], past[:0], past.astype(float), past + 2):
            with self.assertRaises(ValueError):
                Direct(invalid, a, *rest)
        with self.assertRaises(ValueError):
            Direct(past, a + 3, *rest)
