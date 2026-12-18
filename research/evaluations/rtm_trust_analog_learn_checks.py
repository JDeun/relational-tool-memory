"""R1833. Test training balance and observable, slot-specific revisions."""

import unittest

import numpy as np
import rtm_trust_analog_learn as study
import torch


class Learn(unittest.TestCase):
    def test_weight(self):
        states = study.schedule()
        steps = study.exp.order().reshape(8, -1)
        mass = torch.zeros(896, 2, dtype=torch.float64)
        for i, b in enumerate(steps):
            a = states[i, b] != 0
            mass[b, a.long()] += torch.where(
                a, torch.tensor(4 / 7, dtype=mass.dtype), 4.0
            )
        torch.testing.assert_close(mass, torch.full_like(mass, 4.0), atol=1e-12, rtol=0)

    def test_update(self):
        rng = np.random.default_rng(183302)
        p = rng.dirichlet(np.ones(8), size=14)
        pick = np.arange(14) % 7
        wrong = np.arange(14) >= 7
        result = study.update(p, pick, wrong)
        for j, x in enumerate(p):
            if wrong[j]:
                ref = np.eye(8)[1 + pick[j]]
            else:
                ref = x.copy()
                ref[pick[j] + 1] = 0
                ref = ref / ref.sum()
            np.testing.assert_allclose(result[j], ref)

    def test_expectation(self):
        rng = np.random.default_rng(183303)
        probs = rng.dirichlet(np.ones(8), size=30)
        x, z = torch.from_numpy(rng.random((2, 30, 72)))
        expected = x * 0
        for i, s in enumerate(study.trial.MASKS[:8]):
            expected += study.trial.combine(x, z, s) * torch.from_numpy(
                probs[:, i, None]
            )
        torch.testing.assert_close(
            study.encode(x, z, probs), expected, atol=1e-14, rtol=0
        )
