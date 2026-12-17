"""Counterfactual checks of the retained and live predictive variances."""

import unittest

import numpy as np
import rtm_trust_predictive as pred


class EffectTests(unittest.TestCase):
    def test_enumerated_latent_rules(self):
        rng = np.random.default_rng(1208)
        for _ in range(12):
            # World tuples are (old rule, executable rule, response) under each cause.
            n = 5
            x = rng.random((n, 7))
            quiet, old, fault = rng.random((3, n))
            new = rng.dirichlet(np.ones(n)) * old.sum()
            reply = rng.random(n)
            same = rng.random()
            obs = rng.random(n)
            options = []
            table = np.zeros((4, 2, 2))
            tensor = np.zeros((2, n, n))
            for i in range(2):
                p = reply if i else 1 - reply
                a = same if i else 1 - same
                base = np.stack((0.4 * p, 0.6 * p), 1)
                options.append((None, base, a))
                static = np.diag(quiet * obs * a + fault * p)
                moving = np.outer(old, new) * a / old.sum()
                tensor[i] = static + moving
                table[0, i, 0] = tensor[i].sum()
            v = pred.effects(x, table, options, obs, quiet, old, new, fault)
            w = tensor / tensor.sum()
            for name, axis in (("retained", 2), ("present", 1)):
                z = w.sum(axis)
                prob = z.sum(1)
                f = z @ x / prob[:, None]
                expected = np.sum(prob[:, None] * (f - prob @ f) ** 2, axis=0).mean()
                self.assertAlmostEqual(v[name], expected, places=13)
            self.assertAlmostEqual(v["average"], 0.5 * (v["retained"] + v["present"]))
            constant = pred.effects(
                np.ones_like(x), table, options, obs, quiet, old, new, fault
            )
            self.assertLess(constant["average"], 1e-24)
            self.assertEqual(v["identity"], constant["identity"])
