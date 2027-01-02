import unittest

import numpy as np
from rtm_repair_softread_check import reconstruct

_SIGNS = ((1, 1), (-1, -1), (-1, 1), (1, -1))


class AbsoluteOrientation(unittest.TestCase):
    def setUp(self):
        self.q = np.full((4, 16), 0.5)
        self.c = np.linspace(0, 1, 17)
        self.sign = np.tile(
            np.array(_SIGNS)[:, :, None, None] * np.array([1, -1])[:, None],
            (1, 1, 1, 16),
        )
        self.calls = np.zeros((17, 4, 2, 2, 2, 16), np.int8)
        self.state = np.broadcast_to(
            np.arange(4)[None, :, None, None, None, None], self.calls.shape
        ).copy()

    def posterior(self):
        return reconstruct(self.q, self.c, self.sign, self.calls, self.state)

    def test_absolute_order_and_selected_confidence(self):
        self.q[:, :2] = [0, 1]
        prob = self.posterior()
        self.assertEqual(prob.shape, (*self.calls.shape, 4))
        np.testing.assert_allclose(prob.sum(-1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(prob[0, 2, 1, 1, 1, 0], [0.5, 0.5, 0, 0])
        np.testing.assert_allclose(prob[0, 3, 1, 1, 1, 1], [0, 0, 1 / 8, 7 / 8])
        selected = np.take_along_axis(prob, self.state[..., None], -1)
        np.testing.assert_allclose(selected[..., 2:, :], 0.7)
        self.calls.fill(1)
        self.state.fill(0)
        one = self.posterior()
        self.assertAlmostEqual(one[0, 0, 0, 0, 0, 2, 0], 28 / 34)
        self.assertAlmostEqual(one[0, 0, 0, 1, 0, 2, 0], 7 / 16)
        self.state.fill(3)
        np.testing.assert_array_equal(self.posterior(), one)

    def test_only_purchased_evidence(self):
        prior = self.posterior()
        self.sign *= -1
        np.testing.assert_array_equal(prior, self.posterior())
        self.calls.fill(1)
        single = self.posterior()
        self.c[:] = self.c[::-1]
        self.sign[:, 1] *= -1
        changed = self.posterior()
        np.testing.assert_array_equal(single[:, :, 0], changed[:, :, 0])
        self.assertFalse(np.array_equal(single[:, :, 1], changed[:, :, 1]))
        np.testing.assert_array_equal(changed[..., 0, :, :], changed[..., 1, :, :])

    def test_all_hypotheses_against_error_enumeration(self):
        self.calls.fill(2)
        rng = np.random.default_rng(7264)
        self.q[:] = rng.uniform(0.01, 0.99, self.q.shape)
        self.sign[:] = rng.choice((-1, 1), self.sign.shape)
        out = self.posterior()
        for w, v, b, t in np.ndindex(4, 2, 2, 2):
            for k in (0, 7, 16):
                slot = (w + 2 * v + 4 * b + 8 * t) % 16
                p = self.q[w, slot]
                c = self.c[k]
                expected = np.zeros(4)
                seen = (self.sign[w, v, b, slot], self.sign[w, 1 - v, t, slot])
                for pair, prior in zip(_SIGNS, (7 * p, p, 1 - p, 1 - p), strict=True):
                    code = _SIGNS.index(
                        tuple(x * y for x, y in zip(pair, _SIGNS[w], strict=True))
                    )
                    for i, j in np.ndindex(2, 2):
                        if (pair[v] * (-1) ** i, pair[1 - v] * (-1) ** j) == seen:
                            expected[code] += (
                                prior
                                * (0.8, 0.2)[i]
                                * ((1 - c) * (0.8, 0.2)[j] + c * (i == j))
                            )
                np.testing.assert_allclose(
                    out[k, w, v, b, t, slot],
                    expected / expected.sum(),
                    atol=1e-14,
                    rtol=0,
                )

    def test_copied_error_boundary(self):
        self.c.fill(1)
        self.calls.fill(2)
        baseline = self.posterior()
        self.q[:, ::2] = 0
        self.q[:, 1::2] = 1
        np.testing.assert_array_equal(self.posterior(), baseline)
        np.testing.assert_allclose(baseline[0, 0, 0, 0, 0, 0], [28 / 29, 1 / 29, 0, 0])

    def test_invalid_and_unseen(self):
        self.calls[0, 0, 0, 0, :, 0] = 1
        with self.assertRaises(ValueError):
            self.posterior()
        self.calls.fill(1)
        self.state[0, 0, 0, 0, 1, 0] = 1
        with self.assertRaises(ValueError):
            self.posterior()
        self.calls.fill(2)
        for field, bad in (
            ("q", np.nan),
            ("c", -0.1),
            ("sign", 0),
            ("calls", -1),
            ("state", 4),
        ):
            x = getattr(self, field)
            saved = x.flat[0]
            x.flat[0] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.posterior()
            x.flat[0] = saved
