"""Check masked event probabilities against independent hidden-episode enumeration."""

import unittest

import numpy as np
import rtm_carry_online_current_pool_regime_paths_checks as check
import rtm_carry_online_current_pool_withhold_evidence as data


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        args, slots = check.fixture(281701)
        cls.table = np.stack(
            [check.enumerate_prefixes(args, slots, k) for k in range(16)]
        )
        cls.steps = args[3]
        cls.raw = data.tree.tree(args, slots)
        cls.law = np.random.default_rng(281702).dirichlet(np.ones(16))
        cls.errors = np.arange(16)
        cls.which = (cls.errors[:, None] + 2) % (1 + np.arange(4))
        cls.bits = 10

    def calc(self, bits=None, law=None):
        return data.branches(
            self.raw,
            self.steps,
            self.bits if bits is None else bits,
            self.errors,
            self.which,
            self.law if law is None else law,
            10,
        )[0]

    def brute(self, i, r, j):
        joint = np.zeros((2, 2))
        t = self.steps[i]
        for correct in range(2 ** (i + 1)):
            if (correct ^ self.bits) & (1 << j):
                continue
            likelihood = np.exp(self.table[correct, 0, t])
            g = self.table[correct, 2 + j, t]
            for fault, prob in enumerate(self.law):
                mismatch = self.bits ^ r ^ correct ^ fault
                if mismatch % (1 << i):
                    continue
                joint[(mismatch >> i) & 1] += prob * likelihood * np.array([1.0, g])
        return [
            *(joint[:, 1] / joint[:, 0]),
            joint[:, 1].sum() / joint[:, 0].sum(),
            joint[0, 0] / joint[:, 0].sum(),
        ]

    def test_likelihood(self):
        v = self.calc()
        for r, k in np.ndindex(self.which.shape):
            for i, t in enumerate(self.steps):
                if t < self.steps[k] + 2:
                    self.assertFalse(v[r, k, t].any())
                else:
                    np.testing.assert_allclose(
                        v[r, k, t],
                        self.brute(i, r, self.which[r, k]),
                        rtol=0,
                        atol=2e-13,
                    )

    def test_flip_one_response(self):
        a = self.calc()
        for i, t in enumerate(self.steps[1:], 1):
            b = self.calc(bits=self.bits ^ (1 << i))
            np.testing.assert_array_equal(a[:, :, :t], b[:, :, :t])
            np.testing.assert_allclose(
                a[:, :, t, :3], b[:, :, t, [1, 0, 2]], rtol=0, atol=1e-14
            )

    def test_uninformative_channel(self):
        a = self.calc(law=np.full(16, 1 / 16))
        mask = a[..., 3] > 0
        np.testing.assert_allclose(a[..., 3][mask], 0.5, rtol=0, atol=1e-13)
        np.testing.assert_allclose(a[..., 0], a[..., 2], rtol=0, atol=1e-13)


if __name__ == "__main__":
    unittest.main()
