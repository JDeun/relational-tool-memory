"""Synthetic tests of both responses to each of the two diagnostics."""

import unittest

import numpy as np
from rtm_repair_memopair_direct import direct
from rtm_repair_memopair_directcheck import check


def _sample(n=128):
    rng = np.random.default_rng(827298)
    sim = rng.uniform(-0.25, 0.65, (n, 80))
    states = rng.random((n, 8)).argsort(axis=1)
    q, a, b = np.indices((2, 2, 2)).reshape(3, 8)
    table = np.stack([q, a, b, a == b]).astype(int)
    obs = table[rng.integers(4, size=(n, 80))] ^ rng.integers(2, size=(n, 80, 1))
    damage = rng.random((n, 8)).argsort(axis=1)[:, :2]
    obs[np.arange(n)[:, None], sim.argmax(axis=1)[:, None], damage] ^= 1
    return sim, obs, *rng.integers(8, size=(2, n)), states


class IndependentDirectTest(unittest.TestCase):
    def test_damaged_shuffled_panel(self):
        args = _sample()
        out = direct(*args)
        self.assertEqual(check(*args, out), 0)
        with self.assertRaises(AssertionError):
            check(*args, out[:, :, :, ::-1])

    def test_reject_mutation_in_each_method_and_branch(self):
        args = _sample(1)
        out = direct(*args)
        for reply, past, method in np.ndindex(2, 2, 11):
            with self.subTest(reply=reply, past=past, method=method):
                changed = out.copy()
                changed[0, reply, 0, past, method] ^= True
                with self.assertRaises(AssertionError):
                    check(*args, changed)

    def test_tolerance_counts_rows_and_requires_a_whole_rule(self):
        q = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        a = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        sim = np.zeros((1, 80))
        sim[0, 0] = 1e-13
        obs = np.repeat([q, a], 40, axis=0)[None]
        args = sim, obs, [0], [1], np.arange(8)[None]
        out = direct(*args)
        before = check(*args, out)
        # Both rules predict yes at state zero. Their normalized gap
        # for beta=4 is about 5e-15, and their outputs differ at four states.
        out[0, 1, :, 0, 3] = a
        out[0, 1, 2, 0, 6] = False
        self.assertEqual(check(*args, out), before + 5)
        out[0, 1, 2, 0, 3] = True
        with self.assertRaises(AssertionError):
            check(*args, out)
        sim[0, 0] = 1e-8
        for method in (3, 6):
            with self.subTest(method=method):
                out = direct(*args)
                out[0, 1, :, 0, method] = a
                with self.assertRaises(AssertionError):
                    check(*args, out)

    def test_empty_compatible_support_requires_defined_fallback(self):
        args = _sample(1)
        args[1][:] = np.arange(8) // 4
        args[2][0] = 0
        out = direct(*args)
        check(*args, out)
        out[0, 1, 3, 0, 7] = True
        with self.assertRaises(AssertionError):
            check(*args, out)

    def test_invalid_inputs(self):
        args = _sample(2)
        out = direct(*args)
        for j, bad in enumerate(
            (args[0] + np.nan, args[1] - 2, [1, -1], [8, 1], args[4] * 0, out[..., :10])
        ):
            values = [*args, out]
            values[j] = bad
            with self.assertRaises(ValueError):
                check(*values)
