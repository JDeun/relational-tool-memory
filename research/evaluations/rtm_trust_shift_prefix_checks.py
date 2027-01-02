"""R1445. Verify non-anticipation, count alignment and dependence on observations."""

import unittest

import numpy as np
import rtm_trust_shift_prefix_score as scorer

run = scorer.run


class PrefixChecks(unittest.TestCase):
    def test_no_suffix(self):
        class Truncated:
            def __getitem__(self, i):
                if i not in run.ORDER[:5]:
                    raise AssertionError
                return -1

        history = [-1] * 8
        n, prob = run.decide(history, Truncated())
        self.assertEqual(n, 5)
        observed = [-1] * 8
        alternative = observed.copy()
        for j in run.ORDER[5:]:
            alternative[j] = 100
        a, r = run.history(history, observed)
        b, s = run.history(history, alternative)
        self.assertEqual(a["stop"], b["stop"])
        self.assertEqual(r["stop"], prob)
        self.assertEqual(r["continuous"], s["continuous"])
        self.assertNotEqual(r["continuous8"], s["continuous8"])

    def test_counts(self):
        rng = np.random.default_rng(1445)
        for _ in range(36):
            old, live = rng.normal(size=(2, 8))
            sizes, rates = run.history(old, live)
            self.assertEqual(rates["binary0"], 0.5)
            self.assertAlmostEqual(
                rates["continuous8"], run.math.priors(old, live)[0]["joint"]
            )
            self.assertEqual(sizes["continuous"], sizes["stop"])
            log = np.log(4)

            def noisy(x, log=log):
                return np.where(x >= 0, log, -log)

            self.assertAlmostEqual(
                rates["binary8"], run.math.priors(noisy(old), noisy(live))[0]["joint"]
            )

    def test_primary_and_anchors(self):
        y = np.zeros((16, 8, 64))
        links = np.zeros((16, 8), bool)
        links[:, 0] = True
        same = np.arange(16) < 8
        stages = np.zeros_like(y)
        stages[:, 0] = 3
        stages[:, 1] = 4
        rates = {k: np.ones(16) for k in run.history([0] * 8, [0] * 8)[0]}
        sizes = {k: np.full(16, 8) for k in rates}
        arms = {k: np.full_like(y, 0.75) for k in (*rates, *run.KINDS)}
        rates["stop"][:] = 0.0
        sizes["stop"][:] = 6
        arms["attention"][:] = 0.0

        def score():
            return scorer.assess(
                y,
                links,
                stages,
                same,
                rates,
                sizes,
                arms,
                scorer.grade.prior.draws()[:12],
            )

        result = score()
        self.assertTrue(result["stopPass"] and result["internalPass"])
        sizes["stop"][:] = 8
        self.assertFalse(score()["stopPass"])
        arms["softmax"][:] = 0.01
        self.assertFalse(score()["internalPass"])
