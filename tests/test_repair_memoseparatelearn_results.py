"""Pinned policy comparisons and held-out tool isolation for R7963–7965."""

import unittest

import numpy as np
from rtm_repair_memoseparatelearn_fit import fit
from rtm_repair_memoseparatelearn_policy import inputs
from test_repair_memofield_results import get
from test_repair_memopersistregret_results import same


class LearnRegression(unittest.TestCase):
    def test_contrasts(self):
        g = get(7964)
        for key, value in get(7965).items():
            same(g[key], value)
        prior = get(7952)["groups"]
        same(g["groups"][..., [1, 2, 6]], prior[..., [1, 0, 5]])
        s = g["groups"].mean((1, 2))
        same(s, g["summary"])
        base = s[:, 0, :1]
        same(base - s[:, 0, 1:5], g["gain"])
        other = np.stack([s[:, k, 0] for k in [1, 2, 6, 8]] + [s[:, 8, 4]], 1)
        same(base - other, g["lead"])
        wins = []
        for part in np.split(g["groups"], 4, axis=1):
            by = part.mean((1, 2))[:, 0]
            wins.append(by[:, 0] - by[:, 1])
        folds = np.stack(wins, 1)
        same(folds, g["folds"])
        same(
            g["keep"],
            ((folds > 1e-12).sum(1) >= 3)
            & (base - s[:, 0, 1:5] >= 0.005 - 1e-12).all(1),
        )
        same(g["directPass"], (base - other >= 0.02 - 1e-12).all(1))

    def test_no_held_out_votes(self):
        x = get(7963)
        m, v = inputs(get(7945), get(7948))
        for reader, cols in enumerate(([0, 3], [0, 3], [4, 5])):
            model = reader % 2
            for fold in range(4):
                test = slice(16 * fold, 16 * (fold + 1))
                perturbed = v[reader].copy()
                perturbed[:, test] *= -1
                c, w = fit(m[reader], perturbed)
                same(w[fold], x["weights"][reader, fold])
                same(c[:, test], x["choice"][model, :, test][..., cols])
        same(x["choice"][0, ..., 4:], x["choice"][1, ..., 4:])
