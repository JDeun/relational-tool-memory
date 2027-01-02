"""Verify matched donor frequencies by literal enumeration of tiny groups."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_pairidentity",
    )
)
if READY:
    import numpy as np
    import rtm_carry_online_budget_gate_pairidentity as pair
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestPairIdentity(unittest.TestCase):
    def test_exact_joint_and_independent_probabilities(self):
        u = np.array([[1.0, 1.0], [-1.0, 0.5], [0.0, -1.0], [1.0, 1.0]])
        v = np.array([[-1.0, 1.0], [1.0, 1.0], [0.0, -0.5], [-1.0, 1.0]])
        cuts = np.array([0.0, 0.5])
        for n in (1, 3, 4):
            expected = np.zeros((5, n, 9))
            for r in range(n):
                for i in range(n):
                    for j in range(n):
                        for k, (a, b) in enumerate(
                            ((r, r), (i, r), (r, j), (i, i), (i, j))
                        ):
                            idx = pair.prev.gate.index(
                                torch.tensor(u[a] * (v[b] - u[a])), torch.tensor(cuts)
                            ).item()
                            expected[k, r, idx] += 1
            np.testing.assert_allclose(
                pair.distributions(u[:n], v[:n], cuts),
                expected / (n * n),
                rtol=0,
                atol=1e-15,
            )

    def test_pair_coherence_is_not_identity(self):
        u = np.array([[-1.0, 1.0], [1.0, -1.0]])
        p = pair.distributions(u, u, np.zeros(2))
        np.testing.assert_array_equal(p[0], p[3])
        self.assertFalse(np.array_equal(p[3], p[4]))
