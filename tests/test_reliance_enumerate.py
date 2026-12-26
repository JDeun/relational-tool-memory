"""Synthetic risk checks using actual message flips instead of reported bits."""

import unittest

import numpy as np
import rtm_reliance_enumerate as audit
import rtm_reliance_filter as filter_model


def _fixture(arms):
    rng = np.random.default_rng(5947)
    truth = rng.permuted(np.tile([True, False, True, False], (24, 1)), axis=1)
    estimate = filter_model.policies()["estimate"]
    shape = (2, arms, 7, 256, 24, 4)
    mask = rng.random(shape) < 0.42
    mask[:, :, 6] = False
    # Intentionally different prior and conditional probabilities at q=0.5.
    # A policy must discard even an apparently persuasive uninformative report.
    v = {
        "prior": rng.random((2, arms, 24, 4, 3)),
        "conditional": rng.random((2, arms, 24, 4, 2, 3)),
        "weight": rng.random((*shape, 2)),
        "mask": mask,
        "estimate": estimate,
    }
    return v, truth


def _by_error(v, truth, mass):
    # For each nonzero joint event, construct the actual message reported to
    # the reader and explicitly score each of the three remaining questions.
    prior = v["prior"][:, :, None]
    conditional = v["conditional"][:, :, None]
    risk = np.zeros((*v["mask"].shape[:3], 2, 5, 24))
    for world, h, flip in zip(*np.nonzero(mass), strict=True):
        prob = mass[world, h, flip]
        estimate = v["estimate"][:, h]
        report = np.logical_xor(truth, flip)
        weight = v["weight"][:, :, :, h]
        w = np.where(report, weight[..., 0], weight[..., 1])
        for rule in (0, 1):
            paid = v["mask"][:, :, :, h] if rule == 0 else np.ones_like(w, dtype=bool)
            use = paid & (estimate[:, None, None] != 0.5)
            predictions = conditional[..., 1, :] + w[..., None] * (
                conditional[..., 0, :] - conditional[..., 1, :]
            )
            forecasts = np.where(use[..., None], predictions, prior)
            for i in range(4):
                y = np.delete(truth, i, axis=1)
                error = np.sum((forecasts[..., i, :] - y) ** 2, axis=-1)
                risk[..., rule, world, :] += prob * (error + 0.04 * paid[..., i]) / 12
    return risk


class RelianceEnumeration(unittest.TestCase):
    def test_flips_and_paid_decisions_by_history(self):
        v, truth = _fixture(2)
        mass = np.zeros((5, 256, 2))
        mass[0, 0, 0] = mass[1, 0, 1] = 1
        mass[2, 255] = [0.1, 0.9]
        mass[3, 27, 0], mass[3, 170, 1] = 0.8, 0.2
        mass[4, 15, 1], mass[4, 240, 0] = 0.3, 0.7
        tool = _by_error(v, truth, mass)
        self.assertGreater(abs(tool[:, :, 5, :, 0] - tool[:, :, 5, :, 1]).max(), 0.01)
        self.assertLess(audit.check(v, truth, mass, tool), 1e-13)
        tool[1, 1, 5, 1, 4, 17] += 2e-12
        with self.assertRaisesRegex(ValueError, "mismatch"):
            audit.check(v, truth, mass, tool)

    def test_uninformative_reports_cost_the_fee_only_when_paid(self):
        v, truth = _fixture(1)
        mass = filter_model.worlds()["mass"]
        v["estimate"].fill(0.5)
        v["prior"].fill(0.25)
        # Four held positions score each target three times. Two of the
        # four targets have value 1 and two have value 0.
        before = (0.75**2 + 0.25**2) / 2
        tool = np.full((2, 1, 7, 2, 5, 24), before)
        tool[:, :, :, 1] += 0.04 / 3
        fraction = v["mask"].mean(axis=-1)
        for w, history in enumerate(mass.sum(axis=-1)):
            tool[:, :, :, 0, w] += (0.04 / 3) * np.average(
                fraction, weights=history, axis=3
            )
        self.assertLess(audit.check(v, truth, mass, tool), 1e-13)
        tool[:, :, 6, 1] -= 0.04 / 3
        with self.assertRaisesRegex(ValueError, "mismatch"):
            audit.check(v, truth, mass, tool)

    def test_reject_invalid_policy_or_joint_law(self):
        v, truth = _fixture(1)
        mass = filter_model.worlds()["mass"]
        tool = np.zeros((2, 1, 7, 2, 5, 24))
        with self.assertRaisesRegex(ValueError, "sum to one"):
            audit.check(v, truth, mass * 2, tool)
        v["mask"][0, 0, 6, 8, 1, 0] = True
        with self.assertRaisesRegex(ValueError, "skip"):
            audit.check(v, truth, mass, tool)
