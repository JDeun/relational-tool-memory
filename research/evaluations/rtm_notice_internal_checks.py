"""Verify the language and reliability stages without consulting outcomes."""

import unittest

import numpy as np
import rtm_notice_internal as gate
import rtm_notice_limit as bound


class NoticeInternalChecks(unittest.TestCase):
    def test_marginal(self):
        rng = np.random.default_rng(79701)
        p, q, y = rng.random((3, 2000))
        r = bound.excess(p, q, y)
        self.assertAlmostEqual(r["meanLoss"] - r["marginalLoss"], r["irreducibleVsMarginal"])
        self.assertEqual(bound.excess(p, p, y)["irreducibleVsMarginal"], 0)

    def test_prompt_order(self):
        infer = gate.lm.infer
        rows = infer.inputs()
        sub = infer.first_only(rows)
        self.assertEqual(len(sub), 384)
        for i, (context, text, mass) in enumerate(sub):
            self.assertEqual(rows[(i // 2) * 16 + i % 2], [context, text, mass])
            prompt = infer.prompt(context, text)
            self.assertIn("A. No\nB. Yes", prompt)
            self.assertEqual(infer.prompt(context, text, True), prompt.replace("A. No\nB. Yes", "A. Yes\nB. No"))

    def test_ablation(self):
        v = np.random.default_rng(79801).normal(size=(3, 32, 2, 2))
        for i in range(3):
            scores = gate.arms(v, v, i)
            for name in ("off", "refittedOff"):
                np.testing.assert_array_equal(scores["internal"], scores[name])

    def test_symmetry_and_silence(self):
        rng = np.random.default_rng(79802)
        z = rng.uniform(-1, 1, (30, 32))
        final = rng.random(z.shape)
        r = rng.random((*z.shape, 8))
        a = gate.interpret(z, final, r)
        np.testing.assert_allclose(a, gate.interpret(-z, final, r), rtol=0, atol=1e-12)
        np.testing.assert_allclose(r, gate.interpret(0 * z, final, r), rtol=0, atol=1e-12)
        np.testing.assert_allclose(r[:, 0], a[:, 0], rtol=0, atol=1e-12)
        final[:, 10:] = 0
        np.testing.assert_array_equal(a[:, :11], gate.interpret(z, final, r)[:, :11])


if __name__ == "__main__":
    unittest.main()
