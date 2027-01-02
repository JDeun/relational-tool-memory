"""Independent brute force and invariants for the one-record audit."""

import unittest

import numpy as np
import rtm_link_value as v


class ValueChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1173)
        self.bits = rng.integers(0, 2, 16)
        self.table = rng.uniform(1, 5, (2, 12))
        self.obs = v.audit.evidence(np.exp(rng.normal(0, 3, (3, 16))))
        self.w = v.audit.PRIOR

    def test_full_joint_and_loss(self):
        x = self.obs[0]
        p = v.posterior(self.bits, x[None], self.table)[0]
        a = v.audit.replay(self.w, x)[0] @ v.audit.NODES
        ll = []
        utility = []
        for i, j in zip(v.swap.I, v.swap.J, strict=True):
            z = x.copy()
            z[[i, j]] = z[[j, i]]
            cat = v.swap.encode(np.log(z[:, 1] / z[:, 0]))
            ll.append(self.table[self.bits, cat].prod())
            m = v.audit.replay(self.w, z)[0] @ v.audit.NODES
            utility.append((m - a) ** 2)
        ll = np.array(ll) / sum(ll)
        np.testing.assert_allclose(p, ll, atol=1e-14, rtol=0)
        remaining = [
            sum(
                loss * q
                for loss, q, i, j in zip(utility, ll, v.swap.I, v.swap.J, strict=True)
                if pos not in (i, j)
            )
            for pos in range(16)
        ]
        out = v.choose(self.w, x[None], {"case": (self.bits, self.table)})
        np.testing.assert_array_equal(
            out["case_value"][0], v.audit.ties(-np.array(remaining))
        )

    def test_row_permutation_and_inversion(self):
        opts = {
            "a": (self.bits, self.table),
            "b": (1 - self.bits, self.table[::-1]),
            "c": (self.bits, np.ones((2, 12))),
        }
        a = v.choose(self.w, self.obs, opts)
        b = v.choose(self.w, self.obs[::-1], opts)
        for k, row in a.items():
            np.testing.assert_array_equal(row, b[k][::-1])
            np.testing.assert_allclose(row.sum(1), 1)
        for key in ("_value", "_hit"):
            np.testing.assert_array_equal(a["a" + key], a["b" + key])
        np.testing.assert_array_equal(a["no_bit"], a["c_value"])
        np.testing.assert_array_equal(a["c_hit"], a["uniform"])

    def test_zero_effect(self):
        x = np.broadcast_to(self.obs[0, 0], (1, 16, 2))
        a = v.choose(self.w, x, {"a": (self.bits, self.table)})
        for row in a.values():
            np.testing.assert_array_equal(row, np.full((1, 16), 1 / 16))
