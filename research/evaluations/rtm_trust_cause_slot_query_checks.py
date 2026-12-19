"""R1786–88. Test ratio changes and the interaction between a key and the latest check."""

import unittest
from itertools import combinations

import rtm_trust_cause_slot_query_fit as trial
import torch

query = trial.query


class QueryChecks(unittest.TestCase):
    def test_sign_and_total_mass(self):
        rng = torch.Generator().manual_seed(178601)
        z = torch.randn((4, 8, 8), generator=rng, dtype=torch.float64)
        other = z.clone()
        other[..., 7] *= -1
        m = torch.softmax(torch.randn((1, 8, 11), generator=rng, dtype=z.dtype), -1)

        def calc(a):
            bias = 4 * a.tanh()
            b = torch.cat([bias, torch.zeros((4, 8, 3), dtype=z.dtype)], -1)
            p = torch.softmax(m.log() + b, -1)
            return p[..., :7].sum(-1), query.contrasts((p[..., :8] / m[..., :8]).log())

        t, u = calc(z)
        s, v = calc(other)
        torch.testing.assert_close(u, v)
        self.assertGreater((t - s).abs().max().item(), 0.01)
        _, u = calc(query.interact(z))
        _, v = calc(query.interact(other))
        torch.testing.assert_close(u, -v)
        self.assertGreater((u - v).abs().max().item(), 0.01)

    def test_mask_before_product(self):
        z = torch.randn((5, 8, 8), generator=torch.Generator().manual_seed(178602))
        full, past, current, blank = query.interact(trial.net.corners(z)).chunk(4)
        self.assertFalse(blank.any())
        self.assertFalse(past.any())
        self.assertFalse(current[..., :7].any())
        torch.testing.assert_close(full[..., 7], current[..., 7])
        self.assertTrue(full[..., :7].any())

    def test_valid_pairs_only(self):
        n = torch.arange(8)
        x = torch.randn(
            2,
            8,
            8,
            7,
            generator=torch.Generator().manual_seed(178603),
            dtype=torch.float64,
        )
        v = trial.odds_change(x, n)
        for k in range(8):
            brute = max(
                [0.0]
                + [
                    float(
                        (
                            (x[0, k, :, i] - x[0, k, :, j])
                            - (x[1, k, :, i] - x[1, k, :, j])
                        )
                        .abs()
                        .max()
                    )
                    for i, j in combinations(range(k), 2)
                ]
            )
            self.assertAlmostEqual(v[k].item(), brute)
            x[:, k, :, k:] += 1000
        torch.testing.assert_close(v, trial.odds_change(x, n))

    def test_ratio_symmetry(self):
        x = torch.randn(
            2,
            5,
            8,
            7,
            generator=torch.Generator().manual_seed(178604),
            dtype=torch.float64,
        )
        n = torch.tensor([0, 1, 2, 3, 7])
        torch.testing.assert_close(
            trial.odds_change(x, n), trial.odds_change(x.flip(0), n)
        )
        x[0] = x[1]
        self.assertFalse(trial.odds_change(x, n).any())
