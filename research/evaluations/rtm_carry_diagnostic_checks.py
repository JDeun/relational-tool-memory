"""R1646. Validate response choices and hypothesis updates with independent replays."""

import unittest

import numpy as np
import rtm_carry_diagnostic as study
import torch


class DiagnosticChecks(unittest.TestCase):
    def test_gains(self):
        # Direct summation over both the raw and transmitted answer.
        rng = np.random.default_rng(164601)
        mass = rng.dirichlet(np.ones(38 * 16)).reshape(38, 16)
        order = (3, 1, 2)
        for j in (0, 3, 7):
            gains, probs = study.options(mass, j, order)
            for k, point in enumerate(order):
                joint = np.zeros((2, 2, 2))
                for h, row in enumerate(mass):
                    for pattern, w in enumerate(row):
                        for raw in range(2):
                            val = w * study.REPLY[point - 1, raw, pattern]
                            for flip in range(2):
                                channel = (
                                    0.5 if h == 37 else float(study.FLIP[h, j] == flip)
                                )
                                joint[raw ^ flip, pattern & 1, flip] += channel * val
                p = joint.sum((1, 2))
                cond = (
                    np.stack([joint[:, 1].sum(1), joint[:, :, 1].sum(1)], 1)
                    / p[:, None]
                )
                np.testing.assert_allclose(cond, probs[k], atol=1e-12, rtol=0)
                np.testing.assert_allclose(
                    p @ ((cond - p @ cond) ** 2), gains[k], atol=1e-12, rtol=0
                )

    def test_full_path(self):
        rng = np.random.default_rng(164602)
        first, prior = rng.dirichlet(np.ones(5), 2)
        steps = np.arange(1, 16, 2)
        rows = []
        for i in range(16):
            base = rng.dirichlet(np.ones(16), 5)
            obs = base.copy()
            p = i % 3 + 1
            obs[:, np.arange(16) >> p & 1 == 0] = 0
            rows.append((torch.from_numpy(obs), torch.from_numpy(base), p, 1))
        args = first, prior, rows, steps, rng.uniform(0.002, 0.05, (15, 2))
        bits = rng.integers(0, 2, (8, 3))
        fixed = rng.integers(0, 3, 8)
        pred, info, _ = study.simulate(args, bits, fixed)
        study.audit(args, bits, fixed, pred, info)
        for c, k in enumerate((3, 1, 2, 0)):
            picks = info[c, k, :, 0].astype(int)
            delivered = bits[np.arange(8), picks] ^ study.rev.FLIPS[c]
            rows = [
                study.rev.path(args, picks, delivered ^ mask, 0.05)
                for mask in study.rev.INTERVALS
            ]
            rows.append(study.rev.path(args, picks, delivered, 0.5))
            values, scores = np.stack(rows, axis=1)
            w = study.WEIGHTS[:, None] * np.exp(scores)
            expected = (w * values).sum(0) / w.sum(0)
            np.testing.assert_allclose(pred[c, k], expected, atol=1e-12, rtol=0)
        self.assertEqual(study.pick("joint", 2, np.ones((3, 2))), 0)
