"""R2783. Check separate temporal directions by enumerating complete hidden paths."""

import unittest
from itertools import product

import numpy as np
import rtm_carry_online_current_pool_regime_paths as run
import rtm_carry_online_current_pool_regime_paths_score as policy
from rtm_carry_online_current_pool_regimes_checks import episodes, fixture


def enumerate_prefixes(args, slots, pattern):
    first, rule, rows, steps, hazards = args
    n = len(rows)
    prior = []
    regimes = []
    original = []
    temporary = []
    for w, path in episodes(hazards, n):
        for a, b in product(range(3), repeat=2):
            prior.append(w * first[a] * rule[b])
            regimes.append(path)
            original.append(a)
            temporary.append(b)
    path = np.array(regimes)
    a, b = np.array(original), np.array(temporary)
    mass = np.array(prior)
    np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-14, rtol=0)
    checks = {t: (i, k) for i, (t, k) in enumerate(zip(steps, slots, strict=True))}
    rows_out = []
    for t, (table, blank, point, _) in enumerate(rows):
        mask = np.ones(16)
        if t in checks:
            i, k = checks[t]
            order = [point] + [j for j in run.trial.trial.POINTS if j != point]
            bit = (pattern >> i) & 1
            reply = run.trial.trial.REPLY[order[k] - 1][bit]
            mask = np.where(reply > 0.5, 0.95, 0.05)
        change = path[:, t] == 1
        fault = path[:, t] == 2
        obs = table.numpy()
        normal = obs[np.where(change, b, a)]
        # Inspector faults affect the evidence but keep the original target rule.
        likelihood = (
            np.where(fault[:, None], blank.numpy()[a] * obs[b].sum(1)[:, None], normal)
            * mask
        )
        hit = mass * likelihood[:, 1::2].sum(-1)
        mass = mass * likelihood.sum(-1)
        back = np.array(
            [(path[:, r] == 1) & (path[:, t] == 0) & (r < t) for r in steps]
        )
        onset = np.array([(path[:, r] == 0) & change & (r < t) for r in steps])
        total = mass.sum()
        rows_out.append(
            np.r_[
                np.log(total),
                hit.sum() / total,
                back @ mass / total,
                back @ hit / total,
                onset @ mass / total,
                onset @ hit / total,
            ]
        )
    return np.stack(rows_out, axis=1)


class Direction(unittest.TestCase):
    def test_all_bits(self):
        args, slots = fixture(278301)
        raw = run.tree(args, slots)
        n = 2 ** np.searchsorted(args[3], np.arange(10), side="right")
        for pattern in range(16):
            np.testing.assert_allclose(
                raw[:, n.cumsum() - n + pattern % n],
                enumerate_prefixes(args, slots, pattern),
                rtol=0,
                atol=2e-13,
            )
        coarse = run.old.tree(args, slots)
        np.testing.assert_allclose(raw[2:10] + raw[10:], coarse[2:], rtol=0, atol=2e-13)

    def test_no_rule_change(self):
        args, slots = fixture()
        args[4][:, 0] = 0
        self.assertFalse(run.tree(args, slots)[2:].any())

    def test_mass_shift(self):
        # Relative mass changes while both conditional outcomes stay fixed.
        s = np.array(
            [[[0.1, 0.08, 0.3, 0.24], [0.3, 0.06, 0.1, 0.02]], np.zeros((2, 4))]
        )
        b = np.array([0.44, 0.5])
        f = np.array([0.56, 0.5])
        out, err = policy.replace(b, f, s, s.sum(-2))
        np.testing.assert_allclose(out["separate"], f)
        np.testing.assert_allclose(out["sameOnly"], b)
        self.assertLess(err, 1e-14)

    def test_return_only(self):
        a = np.array([[[0.4, 0.1, 0.5, 0.3], [0.0, 0.0, 0.0, 0.0]]])
        out, _ = policy.replace(np.array([0.4]), np.array([0.5]), a, a.sum(-2))
        self.assertAlmostEqual(out["return"][0], 0.325)
        self.assertAlmostEqual(out["onset"][0], 0.5)
        self.assertAlmostEqual(out["sameOnly"][0], 0.325)


if __name__ == "__main__":
    unittest.main()
