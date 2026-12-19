"""R1640–41. Validate timing and causal contrasts on small examples."""

import unittest

import numpy as np
import rtm_carry_retained_score as study
import torch


class RetentionChecks(unittest.TestCase):
    def test_bins_exclude_current_and_reset(self):
        mask = np.zeros((1, 23), bool)
        mask[:, [1, 19]] = True
        parts = study.timing(mask)
        np.testing.assert_array_equal(
            np.flatnonzero(parts["first4"]), [2, 3, 4, 5, 20, 21, 22]
        )
        np.testing.assert_array_equal(np.flatnonzero(parts["next12"]), np.arange(6, 18))
        np.testing.assert_array_equal(np.flatnonzero(parts["later"]), [18])
        self.assertEqual(parts["exposed"].sum(), 20)

    def test_delete_all_but_current(self):
        rng = np.random.default_rng(164001)
        first, prior = rng.dirichlet(np.ones(3), 2)
        steps = np.arange(1, 16, 2)
        rows = []
        for i in range(16):
            blank = rng.dirichlet(np.ones(16), 3)
            obs = blank.copy()
            obs[:, 2:4] = 0
            rows.append((torch.from_numpy(obs), torch.from_numpy(blank), 1, 0))
        hazard = rng.uniform(0.01, 0.05, (15, 2))
        args = (first, prior, rows, steps, hazard)
        bits = rng.integers(0, 2, (8, 3))
        for mode in study.trial.POLICIES:
            predictions, locations = study.trial.ablate(args, bits, mode)
            for j, t in enumerate(steps):

                def only(k, slot, j=j):
                    return int(bits[k, slot]) if k == j else None

                _, m, picks = study.trial.trial.trace(
                    *args[:4], only, hazard, mode, 0.05
                )
                self.assertEqual(picks[j], locations[1, j])
                self.assertAlmostEqual(m[t, :, 1].sum(), predictions[2, t])
                _, p, _ = study.trial.trial.run(args, bits, mode, 0.05, omit=j)
                self.assertAlmostEqual(p[t, :, 1].sum(), predictions[3, t])
