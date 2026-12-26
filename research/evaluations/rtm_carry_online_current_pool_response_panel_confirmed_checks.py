"""R2861. Validate all seven contrasts with independently accumulated paired draws."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_pool_response_panel_confirmed as policy

cohorts = policy.cohorts


class Verification(unittest.TestCase):
    def test_conditional(self):
        wrong = np.array([True, False])
        active = np.array([[False, True, True], [False, False, True]])
        pred = {
            "internal": np.ones((2, 3)),
            "direct": np.full((2, 3), 0.5),
            "relationOff": np.zeros((2, 3)),
        }
        out = policy.route(pred, wrong, active)
        np.testing.assert_array_equal(out["gated"], [[0, 1, 1], [0, 0, 0]])
        np.testing.assert_array_equal(out["gatedDirect"], [[0, 0.5, 0.5], [0, 0, 0]])
        np.testing.assert_array_equal(out["opposite"], [[0, 0, 0], [0, 0, 1]])
        self.assertEqual(policy.PRIMARY[2:4], ("full", "none"))

    def test_joint_limits(self):
        rng = np.random.default_rng(286101)
        loss = rng.random((5, 2, 8, 256))
        den = rng.integers(1, 64, (5, 6, 256))
        den[:, 0] = 64
        num = (loss[:, :, 1:] - loss[:, :, :1])[:, :, :, None, :] * den[:, None, None]
        baseline = {"rows": {}}
        for i, env in enumerate(("usual", "shifted")):
            idx = slice(128 * i, 128 * (i + 1))
            for t, name in enumerate(cohorts.SCHEDULES):
                for j, k in enumerate(policy.PHASES[:2]):
                    vals = np.average(
                        loss[:, t, 4, idx] - loss[:, t, 3, idx],
                        axis=1,
                        weights=den[:, j, idx],
                    )
                    baseline["rows"][f"{name}/{k}/{env}"] = {"byTrial": vals}
        with patch.object(cohorts, "DRAWS", 100):
            result = policy.analyze(num, den, loss, baseline)
        expected = []
        for i, env in enumerate(("usual", "shifted")):
            idx = slice(128 * i, 128 * (i + 1))
            rng = np.random.default_rng(policy.SEEDS[i])
            w = np.stack(
                [
                    rng.multinomial(32, np.full(32, 1 / 32), (100, 4)).reshape(100, 128)
                    for _ in range(5)
                ]
            )
            for t, name in enumerate(cohorts.SCHEDULES):
                for j, control in enumerate(policy.PRIMARY):
                    for r, phase in enumerate(policy.PHASES[:2]):
                        u = num[:, t, j, r, idx]
                        v = den[:, r, idx]
                        boot = np.einsum("bih,bh->i", w, u) / np.einsum(
                            "bih,bh->i", w, v
                        )
                        point = u.sum() / v.sum()
                        row = result["rows"][f"{env}/{name}/{control}/{phase}"]
                        self.assertAlmostEqual(row["mean"], point)
                        sd = np.std(boot, ddof=1)
                        expected.append(abs(boot - point) / sd)
                        np.testing.assert_allclose(
                            row["interval"],
                            point + np.array([-1, 1]) * result["critical"] * sd,
                        )
        maxima = np.sort(np.max(expected, axis=0))
        self.assertAlmostEqual(
            result["critical"], maxima[94] * 0.95 + maxima[95] * 0.05
        )
        self.assertEqual(len(result["rows"]), 56)


if __name__ == "__main__":
    unittest.main()
