"""Independently check the response-write signal, time mask and neutral pair."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_response_write_fit as fit
import torch


class ResponseWrite(unittest.TestCase):
    def test_odds(self):
        v = np.array(
            [
                [[0.25, 0.8, 0.5, 0.5], [0.4, 0.5, 0.3, 0.1]],
                [[0, 0, 0, 0], [0.9, 0.1, 0.5, 0.5]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ]
        )
        e, live = fit.evidence(v)
        np.testing.assert_allclose(e, [-0.5, 0.8, 0.0])
        np.testing.assert_array_equal(live, [[1, 1], [0, 1], [0, 0]])
        r = np.random.default_rng(282601).uniform(0.001, 0.999, (128, 1, 4))
        x = r[:, 0, :] / (1 - r[:, 0, :])
        np.testing.assert_allclose(
            fit.evidence(r)[0],
            (x[:, 0] - x[:, 2]) / (x[:, 0] + x[:, 2]),
            atol=1e-13,
            rtol=0,
        )

    def test_no_future(self):
        rng = np.random.default_rng(282602)
        v = np.zeros((3, 64, 4))
        v[:, 21] = [0.2, 0.8, 0.5, 0.5]
        x = torch.from_numpy(rng.normal(size=(3, 64, 20)))
        x[..., 15] = 0.5
        t = torch.ones((1, 20), dtype=x.dtype)

        def calc():
            e, live = fit.evidence(v)
            return fit.gate(
                x,
                x.new_zeros(20),
                torch.from_numpy(e[:, None]),
                t,
                torch.from_numpy(live),
            )

        first = calc()
        v[:, 22:] = rng.random((3, 42, 4))
        self.assertTrue(torch.equal(first, calc()))
        v[:, 21] = [0.8, 0.2, 0.5, 0.5]
        second = calc()
        self.assertTrue(torch.equal(first[:, :21], second[:, :21]))
        self.assertFalse(torch.equal(first[:, 21:], second[:, 21:]))
        v[:, 21] = [0.5, 0.5, 0.5, 0.5]
        self.assertTrue((calc() == 0.5).all())

    def test_pair(self):
        rows = np.random.default_rng(282603).normal(size=(2, 3, 2, 8))
        rows[..., 1, 4] = rows[..., 1, 3] - rows[..., 1, 2]
        pair = fit.rows(rows, np.ones((2, 3)))
        np.testing.assert_array_equal(pair[..., 0, 1, 4], 1.0)
        np.testing.assert_array_equal(pair[..., 1, 1, 4], 0.0)
        for item in (0, 1):
            recovered = pair[..., item, :, :].copy()
            recovered[..., 1, 4] = recovered[..., 1, 3] - recovered[..., 1, 2]
            np.testing.assert_array_equal(recovered, rows)
        rows[..., 1, 4] += 1.0
        with self.assertRaises(AssertionError):
            fit.rows(rows, np.zeros((2, 3)))


if __name__ == "__main__":
    unittest.main()
