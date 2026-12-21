"""Synthetic gate training, paired sampling and parameter layout checks."""

import unittest

import numpy as np
import rtm_repair_riskwrite_train as train
import torch


def direct(row, scaled):
    return 4 * scaled.sum(-1)


class RiskWriteTrain(unittest.TestCase):
    def setUp(self):
        i = torch.arange(2048)
        self.row = i % 24
        risk = 0.05 + 0.90 * ((i // 2) % 2).float()
        relation = 2 * (i % 2).float() - 1
        individual = ((i // 4) % 2).float() - 0.5
        self.x = torch.stack((individual, relation, risk, risk * 0.2), dim=1)
        self.y = (relation * (1 - 2 * risk) > 0).float()

    def test_flat_parameter_layout_for_multiple_leading_axes(self):
        theta = torch.linspace(-0.5, 0.5, 42, dtype=torch.float64)
        x = self.x[:12].double().view(2, 2, 3, 4)
        values = []
        for individual, relation, rho, std in x.reshape(-1, 4).numpy():
            h = np.tanh(
                theta[:16].numpy().reshape(8, 2) @ [1 - 2 * rho, 4 * std]
                + theta[16:24].numpy()
            )
            gate = np.tanh(theta[24:40].numpy().reshape(2, 8) @ h + theta[40:].numpy())
            values.append(gate * [individual, relation])
        np.testing.assert_allclose(
            train.encode(theta, x).numpy(),
            np.array(values).reshape(2, 2, 3, 2),
            rtol=0,
            atol=1e-14,
        )
        with self.assertRaises(ValueError):
            train.encode(theta[:41], x)

    def test_matched_batches_reproducibility_and_convergence(self):
        seen = []

        def record(row, scaled):
            seen.append(row.clone())
            return direct(row, scaled)

        rng = torch.get_rng_state()
        out = train.fit(record, self.x, self.row, self.y, 686806)
        again = train.fit(direct, self.x, self.row, self.y, 686806)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(out["batch"].shape, (160, 256))
        self.assertEqual(out["loss"].shape, (2, 160))
        self.assertEqual(out["internal"].shape, (42,))
        self.assertTrue((out["batch"] >= 0).all() and (out["batch"] < 2048).all())
        self.assertLess(len(np.unique(out["batch"][0])), 256)
        np.testing.assert_array_equal(
            torch.stack(seen).numpy(), self.row.numpy()[out["batch"]]
        )
        for name in ("internal", "direct", "loss", "batch"):
            np.testing.assert_array_equal(out[name], again[name])
        np.testing.assert_array_equal(out["internal"], out["direct"])
        np.testing.assert_array_equal(out["loss"][0], out["loss"][1])
        self.assertLess(out["loss"][0, -10:].mean(), 0.05)
        gated = train.encode(torch.from_numpy(out["internal"]), self.x)
        self.assertTrue(torch.equal((gated.sum(-1) > 0).float(), self.y))

    def test_different_readout_changes_only_internal_gradient(self):
        gain = torch.tensor(-4.0, requires_grad=True)
        out = train.fit(
            lambda row, z: gain * z.sum(-1), self.x, self.row, self.y, 686807
        )
        self.assertIsNone(gain.grad)
        self.assertFalse(np.array_equal(out["internal"], out["direct"]))
        self.assertTrue((out["loss"][:, -10:].mean(1) < 0.05).all())

    def test_reject_malformed_samples_and_detached_readout(self):
        for x, row, y in (
            (self.x[:-1], self.row, self.y),
            (self.x, self.row.int(), self.y),
            (self.x, self.row + 1, self.y),
            (self.x, self.row, self.y + 0.5),
            (self.x.double(), self.row, self.y),
            (self.x * float("nan"), self.row, self.y),
        ):
            with self.assertRaises(ValueError):
                train.fit(direct, x, row, y, 3)
        with self.assertRaises(ValueError):
            train.fit(lambda row, z: z.sum(-1).detach(), self.x, self.row, self.y, 3)
