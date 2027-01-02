import unittest
from itertools import product

import numpy as np
import torch
from rtm_relay_models import encode
from rtm_relay_transfer import draw, reference
from rtm_relay_update import decisions


class IndependentPrior(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.net = reference()
        self.e = draw(75, 12).evidence

    def test_explicit(self):
        w, p, _ = self.net(*encode(self.e), mode="known")
        tags, reports, audit = self.e.tags[0], self.e.reports[0], self.e.audit[0]

        def prob(s, h, k):
            return ([0.96, 0.89, 0.94, 0.98] if h == k else [0.28, 0.47, 0.39, 0.34])[
                tags[s]
            ]

        weights = []
        for u, v in product(range(3), repeat=2):
            score = (0.74 + 0.26 / 3 if u == v else 0.26 / 3) / 3
            for r in range(6):
                s = int(r >= 2)
                masses = []
                for value in range(4):
                    q = 0.25
                    for k in range(3):
                        a = prob(s, (u, v)[s], k)
                        q *= a if reports[r, k] == value else (1 - a) / 3
                    masses.append(q)
                score *= sum(masses)
                np.testing.assert_allclose(
                    p[0, 3 * u + v, r].detach().numpy(),
                    np.array(masses) / sum(masses),
                    atol=1e-12,
                    rtol=1e-12,
                )
            total = 0
            for a, b in product(range(3), repeat=2):
                mass = (0.5 if a == u else 0.25) * (0.5 if b == v else 0.25)
                for s in range(2):
                    for k in range(3):
                        success = prob(s, (a, b)[s], k)
                        mass *= success if audit[s, k] else 1 - success
                total += mass
            weights.append(score * total)
        np.testing.assert_allclose(
            w[0].detach().numpy(),
            np.array(weights) / sum(weights),
            atol=1e-12,
            rtol=1e-12,
        )

    def test_ignore(self):
        x = encode(self.e)
        a = self.net(*x, mode="blind")[0]
        b = self.net(x[0], x[1], 1 - x[2], mode="blind")[0]
        self.assertTrue(torch.equal(a, b))

    def test_actions(self):
        obs = []
        d, _ = decisions(
            {"known": self.net},
            "known",
            self.e,
            lambda k, i, a: obs.append((k, i)) or 0,
        )
        self.assertEqual(len(obs), len(set(obs)))
        self.assertTrue(np.all(d[:, 0] >= 0))
