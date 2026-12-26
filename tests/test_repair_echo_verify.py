"""Synthetic checks for the intervention audit without stored predictions."""

import unittest

import numpy as np
import rtm_repair_echo_verify as audit


class EchoAudit(unittest.TestCase):
    def test_conditional_measurements(self):
        law = audit.analytic()
        np.testing.assert_allclose(law["mass"].sum(-1), 1)
        np.testing.assert_allclose(
            law["first"].sum(2), np.repeat(law["mu"][:, None, :], 10, axis=1)
        )
        # An agreement can be caused by the leak, while a conflict excludes it.
        np.testing.assert_allclose(law["mass"][:, 2, 0], [0, 4 / 7])
        np.testing.assert_allclose(law["mass"][:, 3, 0], [1, 1])
        # The current and archived isolated B calls have the same signal
        # distribution, but different signed joint moments for the current B.
        np.testing.assert_allclose(law["mass"][:, 7], law["mass"][:, 9])
        z = np.array([-1.0, 1.0])
        np.testing.assert_allclose(law["first"][:, 9, :, 1] @ z, 0.5)
        np.testing.assert_allclose(
            law["first"][:, 7, :, 1] @ z, law["mu"][:, 1] ** 2 / 2
        )

    def test_one_or_eight_tie_and_cost(self):
        p = np.zeros(audit.CONTEXT[2:])
        p[1] = 1
        _, v, which = audit.optimal(p)
        np.testing.assert_allclose(v[:, 0, 0], 0.825)
        np.testing.assert_array_equal(which[:, :, 0, ..., 0], 1)
        np.testing.assert_array_equal(which[:, :, 0, ..., 1], 0)
        np.testing.assert_allclose(v[:, 0, 1, ..., 9], 0.75)
        np.testing.assert_array_equal(which[:, 0, 1], 9)
        np.testing.assert_array_equal(which[0, 1, 1], 2)
        # Reversing the cache at archived agreement separates E on 2/7 of
        # trials. Correct weak predictions are 11/12 and 11/20 by branch.
        np.testing.assert_allclose(
            v[0, 1, 1, ..., 2], 8 * ((2 / 7) * (11 / 12) + (5 / 7) * (11 / 20))
        )

    def test_roles_orientation_and_switch(self):
        answer = np.ones((*audit.CONTEXT, 10, 2, 2), dtype=np.int8)
        answer[..., 9, 0, 0] = -1
        # At switch=1 reverse only the later answer of the informed reader.
        answer[-1, ..., 1] = -1
        which = np.zeros((*audit.CONTEXT, 2), dtype=np.int8)
        which[..., 0] = 9
        side = np.arange(64) % 2
        result = audit.rates(answer, which, side)
        for s in (0, 1):
            hits = np.where(side == s, 0.825, 5 / 12)
            recheck = np.where(side == s, 13 / 24, 0.75)

            def check(key, i, h, k, want, s=s):
                actual = result[key][i, h, :, :, :, s, :, :, k]
                np.testing.assert_allclose(actual, np.broadcast_to(want, actual.shape))

            check("fixed", 3, 0, 9, recheck)
            check("chosen", 3, 0, 0, recheck)
            check("chosen", 0, 1, 1, hits)
            check("fixed", 3, 1, 9, (recheck + 7 * hits) / 8)
            check("informed", 3, 1, 9, (recheck + 7 * (1 - hits)) / 8)
        which.flat[0] = 0
        with self.assertRaises(ValueError):
            audit.rates(answer, which, side)

    def test_audit_rejects_inconsistent_records(self):
        weak = np.random.default_rng(6929).random(audit.CONTEXT[2:])
        answer, value, which = audit.optimal(weak)
        policy = {"answer": answer, "which": which, "weak": weak, "value": value}
        side = np.arange(64) % 2
        score = {"side": side, **audit.rates(answer, which, side)}
        law = audit.analytic()
        result = audit.verify(law, policy, score)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checked"], 22 * np.prod(audit.CONTEXT))
        for x in (score["chosen"], law["first"], value):
            saved = x.flat[0]
            x.flat[0] += 1e-6
            with self.assertRaises(ValueError):
                audit.verify(law, policy, score)
            x.flat[0] = saved
        which.flat[0] = 1 if which.flat[0] != 1 else 2
        with self.assertRaises(ValueError):
            audit.verify(law, policy, score)
