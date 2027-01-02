"""FURL analytic examples only. No panel generation or WAKE fixture calls."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_furl as furl


class Identity:
    @staticmethod
    def layer(x, j):
        if j not in (3, 4):
            raise ValueError("Unexpected layer")
        return x


@unittest.skipIf(torch is None, "requires torch")
class Furl(unittest.TestCase):
    def test_handwritten_states(self):
        k, v = furl._axes()
        h = torch.stack([k + 2 * v, -k + v, k - v, -k - 2 * v, k, -k])
        x = torch.stack((h, h, torch.zeros_like(h)), dim=1)
        y = torch.tensor([1, -1, 1, -1, 1, -1], dtype=torch.float64)
        m = torch.tensor([1, 1, -1, -1, -1, 1 / 3], dtype=torch.float64)
        gate = furl._gate(x, k)
        delta = (gate * m[:, None])[..., None] * v
        changed = furl._write(x, delta, v, True)
        torch.testing.assert_close(changed[:, :-1] @ v, gate * m[:, None])
        torch.testing.assert_close(changed[:, -1], x[:, -1])
        torch.testing.assert_close(changed[:, :-1] @ k, x[:, :-1] @ k)
        trial = furl.evaluate(Identity(), x, y, m, 4)
        report = furl.summarize({"toy": trial})
        self.assertLess(report["maxCoefficientError"], 1e-12)
        self.assertTrue(report["flags"]["parityAgreement"])
        self.assertFalse(report["flags"]["jointBetterOutput"])
        self.assertEqual(report["all"]["keySum"]["both"], 2)
        self.assertEqual(
            report["all"]["outputReplaceBoth"], report["all"]["replaceBoth"]
        )
        for magnitude in ("1", "1/3"):
            self.assertEqual(report["byMagnitude"][magnitude]["keySum"]["rows"], 1)

    def test_zero_scores_not_counted_as_reversals(self):
        a = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
        b = torch.tensor([-1.0, -1.0, 2.0], dtype=torch.float64)
        out = furl._counts(a, b, torch.ones_like(a), (a - b) / 2, (a + b) / 2)
        self.assertEqual(out["opposite"], 1)
        self.assertEqual(out["both"], 1)
        self.assertEqual(out["equalMagnitude"], 1)
        self.assertEqual(out["scoreTies"], 1)
        self.assertEqual(out["boundaryMismatches"], 0)
