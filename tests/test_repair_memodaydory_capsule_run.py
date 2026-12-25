"""Integration checks using synthetic inputs disjoint from the registered seeds."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_capsule_audit as audit
    import rtm_repair_memodaydory_capsule_run as run


@unittest.skipIf(torch is None, "requires torch")
class CapsuleRunTests(unittest.TestCase):
    def test_unregistered_training_and_traces(self):
        with patch.object(run.core, "YN", (1, 2)):
            net, batches = run.fixtures(torch.float32, (811203, 811202))
            t = run.learn(net, batches)
            weights = (t["w"], t["r"], t["coef"])
            new, x = run.fixtures(torch.float32, (811211,))
            z = run.evaluate(new, x, weights, np.random.default_rng(33))
            self.assertEqual(z["h13"].shape, (1, 8, 8, 8))
            self.assertEqual(z["scores"].shape, (3, 1, 8, 8))
            for rep in z["scores"]:
                self.assertTrue(audit._same(rep, z["final"]))
            self.assertTrue((z["widths"][:, :, :14] == 28).all())
            self.assertTrue((z["widths"][:, 2:, 14:] == 2).all())
            self.assertTrue((z["widths"][:, :2, 14:] == 28).all())
            np.testing.assert_array_equal(
                z["peak"], np.maximum(z["before"], z["after"])
            )
            for field in ("h14", "h51", "final"):
                np.testing.assert_array_equal(z[field][:, 2], z[field][:, 5])
                np.testing.assert_array_equal(z[field][:, 3], z[field][:, 6])
            np.testing.assert_array_equal(z["proposal"][:, 3], -z["proposal"][:, 4])
            np.testing.assert_array_equal(z["raw"][:, 2], z["raw"][:, 7])
            self.assertFalse(z["proposal"][:, 5].any())
            self.assertTrue(z["proposal"][:, 3].any())
            with self.assertRaises(ValueError):
                run.predict(new, x[0], weights, "teacher")

    def test_teacher_sign_and_robust_gate(self):
        f = np.ones((8, 8, 8))
        f[:, 0, 0] = 0
        f[:, 3, 0] = -1
        result = audit.fidelity(f)
        self.assertTrue(result["passed"])
        self.assertEqual(result["referencePositive"], 56)
        self.assertEqual(result["arms"]["write"]["both"], 32)
        self.assertEqual(result["arms"]["direct"]["omissionGaps"], [7] * 8)
        f[1:, 7, 0] = 0
        result = audit.fidelity(f)
        self.assertTrue(result["overall"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["arms"]["direct"]["omissionGaps"], [0] + [1] * 7)
        f[0, 7, 0] = 0
        self.assertFalse(audit.fidelity(f)["overall"])
        with self.assertRaises(ValueError):
            audit.fidelity(f[1:])

    def test_parity_and_corrupt_arms(self):
        order = np.zeros((3, 8, 8), np.int64)
        widths = np.ones(8, np.int64) * 20
        data = {k: np.ones((8, 8, 8, 8), np.float32) for k in ("h13", "h14", "h51")}
        data.update(
            order=order,
            widths=np.full((8, 8, 52), 20, np.int64),
            raw=np.ones((8, 8, 8), np.float32),
            final=np.ones((8, 8, 8)),
            scores=np.ones((3, 8, 8, 8)),
            proposal=np.zeros((8, 8, 8, 8), np.float32),
        )
        data["widths"][:, 2:, 14:] = 2
        self.assertTrue(audit.parity(data, widths, order)["passed"])
        for name in ("widths", "h13", "h14", "h51", "raw", "final", "proposal"):
            data[name][0, 5, 0] += 1
            self.assertFalse(audit.parity(data, widths, order)["passed"], name)
            data[name][0, 5, 0] -= 1
        with self.assertRaises(ValueError):
            audit.parity(data, widths, order + 1)


if __name__ == "__main__":
    unittest.main()
