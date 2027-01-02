"""Reload the trained interaction parameters and independently check matched inputs."""

import unittest

import numpy as np
import torch
from rtm_prefix_locks import PINS
from rtm_repair_memoquotapair_layer import Memory
from test_repair_memofield_results import get


@unittest.skipUnless(8055 in PINS, "Awaiting interaction archives")
class InteractionResults(unittest.TestCase):
    def test_reload(self):
        for j in range(2):
            old, new = get(8042 + j), get(8051 + j)
            for name in ("slot", "external"):
                state = {
                    k[len(name) + 1 :]: torch.from_numpy(v)
                    for k, v in new.items()
                    if k.startswith(name + "_")
                }
                width = state["write.0.weight"].shape[0]
                net = Memory(width)
                net.load_state_dict(state, strict=True)
                self.assertEqual(
                    sum(v.numel() for v in net.parameters()),
                    sum(v.size for k, v in old.items() if k.startswith(name + "_"))
                    + 80,
                )
                self.assertTrue(state["encode.3.cross.weight"].abs().max().item() > 0)
                with torch.no_grad():
                    keys = torch.from_numpy(new["keys"])
                    self.assertTrue(torch.isfinite(net(keys)).all())
            for name in (
                "keys",
                "steps",
                "task",
                "tokens",
                "positions",
                "markers",
                "laneIDs",
                "amountIDs",
                "layer",
            ):
                np.testing.assert_array_equal(new[name], old[name])
            for arm in (1, 2):
                np.testing.assert_array_equal(new["pred"][:, arm], old["pred"][:, arm])
            self.assertLessEqual(new["generalError"], 0.003)

    def test_summary(self):
        z = get(8054)
        check = get(8055)
        for k, v in check.items():
            np.testing.assert_allclose(v, z[k], rtol=0, atol=1e-12)
        y = get(8053)
        np.testing.assert_array_equal(y["direct"], get(8044)["direct"])
        for j in range(2):
            new = get(8051 + j)
            for k in ("laneLogits", "amountLogits", "pred"):
                np.testing.assert_array_equal(new[k], y[k][j])
        np.testing.assert_allclose(
            z["gain"], z["summary"][:, 0, 1] - get(8045)["summary"][:, 0, 1]
        )
        np.testing.assert_array_equal(
            z["improve"], (z["gain"] >= 0.05) & z["pass"] & z["use_pass"]
        )
