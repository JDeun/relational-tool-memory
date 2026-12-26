import unittest

import numpy as np
import rtm_repair_retrust_decision as decision
import rtm_repair_retrust_verify as verify

score = decision.score
search = score.search


class TrustDecision(unittest.TestCase):
    def test_step_and_censoring(self):
        p = np.full((4, 4, 2, 32, 720, 2), 0.5)
        for path in range(32):
            x = p[:, 1, :, path, :, path % 2]
            x[:3, :, 246:490] = 0.6
            x[:3, :, 490:] = 0.4
        x = score.transitions(p, p * p)
        np.testing.assert_array_equal(x[:3, 0, ..., 1], 6)
        np.testing.assert_array_equal(x[:3, 1, ..., 1], 10)
        np.testing.assert_array_equal(x[-1, ..., 1], 240)
        np.testing.assert_array_equal(x[-1, ..., 2], 1)
        np.testing.assert_array_equal(x[..., 3], 0)
        np.testing.assert_allclose(x[:3, 0, ..., 0], (6 * 0.25 + 42 * 0.36) / 48)
        np.testing.assert_allclose(x[:3, 1, ..., 0], (10 * 0.36 + 38 * 0.16) / 48)

    def test_all_requirements(self):
        base = np.array([-0.002, 0.002, 0, 0, 0, 0, 0.001, 0.001])
        limits = np.stack([base - 0.1, base])
        limits[1, 0] = 0
        self.assertTrue(decision.decide(base, limits).all())
        for k in (0, 1, 2, 3, 6, 7):
            bad = base.copy()
            bad[k] += 0.000001 if k < 6 else -0.000001
            self.assertEqual(decision.decide(bad, limits).sum(), 6)
        limits[1, 0] = 1e-6
        self.assertEqual(decision.decide(base, limits).sum(), 6)

    def test_reconstruct(self):
        for n, name, module in [
            (6690, "score", score),
            (6691, "verify", verify),
            (6692, "decision", decision),
        ]:
            _, result = module.report()
            pinned = search.io.load(search.file(n, name), search.PINS[n])
            self.assertEqual(set(result), set(pinned))
            for k, v in result.items():
                np.testing.assert_allclose(v, pinned[k], atol=1e-12, rtol=0)
