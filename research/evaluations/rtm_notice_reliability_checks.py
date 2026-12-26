"""Online timing, paired permutations and quadrature checks for R792."""

import unittest

import numpy as np
import rtm_notice_reliability as trial


class TimingChecks(unittest.TestCase):
    def test_causal(self):
        u = np.random.default_rng(79202).random((32, 32))
        v = u.copy()
        v[:, 16:] = 1 - u[:, 16:]
        h = trial.online(u)["adaptive"]
        np.testing.assert_array_equal(h[:, :17], trial.online(v)["adaptive"][:, :17])
        np.testing.assert_allclose(h, 1 - trial.online(1 - u)["adaptive"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(h[:, 0], 0.5, rtol=0, atol=1e-12)

    def test_perfect_and_random(self):
        u = np.full((2, 32), 0.5)
        u[0] = 1
        h = trial.online(u)["adaptive"]
        np.testing.assert_allclose(h[0], np.arange(1, 33) / np.arange(2, 34), rtol=0, atol=1e-12)
        np.testing.assert_allclose(h[1], 0.5, rtol=0, atol=1e-12)

    def test_pairing(self):
        x = np.zeros((32, 2, 64, 4))
        y = np.tile(np.arange(32)[:, None], (1, 64))
        *_, label, swap, u = trial.paths(x, y)
        np.testing.assert_array_equal(swap[:512], ~swap[512:])
        np.testing.assert_array_equal(u[:512], u[512:])
        np.testing.assert_array_equal(label[:512], label[512:])
        np.testing.assert_array_equal(np.sort(label[:, :, 0]), np.tile(np.arange(32), (1024, 1)))


if __name__ == "__main__":
    unittest.main()
