"""Synthetic assignment, fitting, reuse, and independent scorecard checks."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_twostate_prepare as local

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_twostate_apply as call
    import rtm_repair_memodaydory_twostate_run as run
    import rtm_repair_memodaydory_twostate_score as scoring


@unittest.skipIf(torch is None, "requires torch")
class TestTwoState(unittest.TestCase):
    def test_layout_and_gate_on_alternate_seed(self):
        rng = np.random.default_rng

        def substitute(seed):
            return rng(5852 if seed == 976601 else seed)

        with patch.object(np.random, "default_rng", substitute):
            # Fictional record indices encode both truths directly for this test.
            rows = np.tile(["q0", "q1", "11", "10", "01", "00"], (8, 2, 1))
            pairs = local.build(rows)
            yes, conflict, english = scoring.targets()
            for i, (q, a, b) in enumerate(pairs):
                j = int(q[-1])
                np.testing.assert_array_equal(
                    yes.reshape(32, 2)[i], [s[j] == "1" for s in (a, b)]
                )
            self.assertEqual(conflict.sum(), 16)
            self.assertEqual(english.sum(), 16)
            target = np.where(yes, 1, -1).astype(np.float32)
            scores = np.tile(target, (13, 1, 1, 1))
            scores[:, 0, 0] *= -1
            scores[10] = target
            scores[1] = -target
            raw = {
                "scores": scores,
                "order": run.schedule(),
                "lengths": np.full((8, 8), 50, np.int64),
                "ns": np.tile(np.arange(8, dtype=np.int64) + 100, (13, 1)),
                "peak": np.full((13, 8), 1000, np.int64),
                "baseline": np.full((13, 8), 900, np.int64),
            }
            raw["peak"][10] = 1050
            summary = scoring.evaluate(raw)
            verified = scoring.check(raw, summary)
            self.assertTrue(verified["superior"])
            self.assertIsNone(verified["perCorrect"][1])
            self.assertEqual(verified["bestDirect"], 2)
            raw["peak"][10, 0] += 1
            self.assertFalse(scoring.evaluate(raw)["cost"])
            with self.assertRaises(AssertionError):
                scoring.check(raw, summary)
            raw["peak"][10] = 1000
            for arm, key in [
                (7, "specific"),
                (12, "relation"),
                (11, "moreCorrect"),
                (3, "improved"),
            ]:
                initial = scores[arm].copy()
                scores[arm] = target
                changed = scoring.check(raw, scoring.evaluate(raw))
                self.assertFalse(changed[key])
                self.assertFalse(changed["superior"])
                scores[arm] = initial
            raw["order"][3, 0] = raw["order"][3, 1]
            with self.assertRaises(AssertionError):
                scoring.evaluate(raw)

    def test_pilot_fitting_and_sharing(self):
        rng = np.random.default_rng(5853)

        def vals(*shape):
            return rng.standard_normal(shape).astype(np.float32)

        data = {
            "base": vals(1, 16),
            "pre": vals(1, 16, 12),
            "x": vals(1, 16, 25),
            "z": vals(1, 16, 25),
        }
        y = np.repeat([0.0, 1.0], 8).astype(np.float32)
        old = {}
        for path, rank, width in (("directX", 1, 1), ("directZ", 1, 1), ("rtm", 4, 12)):
            old[path + "W"] = vals(1, 25, rank)
            old[path + "V"] = vals(1, rank, width)
        arrays = local.fitted(data, y, old)
        weights = run.weights(arrays)
        self.assertEqual(tuple(weights), call.ARMS)
        for arm, source in (
            ("strongX", "directX"),
            ("pairStrongX", "pairX"),
            ("pairNoRelation", "pairRTM"),
        ):
            self.assertIs(weights[arm], weights[source])
        for mode in ("row", "pair"):
            for tag, k in (("X", "x"), ("Z", "z"), ("RTM", "x")):
                w, v, mu = weights[mode + tag]
                feat = torch.from_numpy(data[k][0])
                torch.testing.assert_close(mu, feat[:, :12].mean(0))
                transformed = call.transform(feat, mu, mode).double().numpy()
                jac = (
                    data["pre"][0].astype(float) @ v.numpy().T
                    if tag == "RTM"
                    else np.ones((16, 1))
                )
                design = np.einsum("ij,ik->ijk", transformed, jac).reshape(16, -1)
                reg = 0.1 * np.mean((jac**2).sum(1))
                target = (4 * y - 2) - data["base"][0]
                primal = np.linalg.solve(
                    design.T @ design + reg * np.eye(design.shape[1]), design.T @ target
                )
                np.testing.assert_allclose(
                    w.numpy().ravel(), primal, rtol=1e-5, atol=1e-6
                )
        arrays["rowRTMV"] = np.zeros((1, 1), np.float32)
        with self.assertRaises(ValueError):
            run.weights(arrays)


if __name__ == "__main__":
    unittest.main()
