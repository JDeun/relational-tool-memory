"""Independent checks for eligibility, paired moves and inverse restoration."""

import importlib.util
import unittest

READY = all(
    importlib.util.find_spec(k) is not None
    for k in (
        "numpy",
        "torch",
        "scipy",
        "clarabel",
        "rtm_carry_online_budget_gate_cellswap",
    )
)
if READY:
    import rtm_carry_online_budget_gate_cellswap as study
    import torch


@unittest.skipUnless(READY, "Requires RTM evaluation dependencies")
class TestCellSwap(unittest.TestCase):
    def test_exclude_early_and_late(self):
        x = torch.zeros(10, 7, dtype=torch.float64)
        x[1:, 2] = 1
        x[-1, 3] = 1
        x[5:, 1] = 1
        raw = x.clone()
        ix, perm, _ = study.middle([x], 2)
        self.assertTrue(torch.equal(x, raw))
        self.assertEqual(ix.tolist(), list(range(1, 9)))
        self.assertTrue((x[ix[perm], 1] == x[ix, 1]).all())
        self.assertTrue(torch.equal(perm, study.middle([x], 2)[1]))

    def test_interventions(self):
        u = torch.tensor([[[1.0, -1.0]], [[2.0, 1.0]], [[-1.0, -1.0]]])
        v = torch.tensor([[[2.0, 1.0]], [[1.0, 2.0]], [[1.0, -2.0]]])
        d = torch.tensor([[1, 2, 0]])
        cuts = torch.zeros(1, 2)
        out = dict(study.shifted(u, v, cuts, d, 2))

        def code(a, b):
            x = a * (b - a)
            return 4 + 3 * x[..., 0].sign() + x[..., 1].sign()

        self.assertTrue(torch.equal(out["past"], code(u[d], v)))
        self.assertTrue(torch.equal(out["recent"], code(u, v[d])))
        self.assertTrue(torch.equal(out["pair"], code(u[d], v[d])))
        self.assertTrue(torch.equal(out["restored"], code(u, v)[None]))
        mid = dict(study.shifted(u, v, cuts, d, 1))
        self.assertTrue(torch.equal(mid["middle"], mid["original"][0][d]))
