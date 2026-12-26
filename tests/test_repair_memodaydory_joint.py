"""Synthetic checks for joint calibration, Bellman decisions and probe limits."""

import unittest
from math import comb

import numpy as np
import rtm_repair_memodaydory_jointplan as plan
from rtm_repair_memodaydory_joint import past
from rtm_repair_memodaydory_jointmeasure import joint
from rtm_repair_memodaydory_jointproof import verify


class JointPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table, roots = plan.policy()
        cls.exact = plan.expected(roots)

    def test_paired_calibration_rounds(self):
        sample = past(16)
        episodes = sample["episodes"]
        self.assertEqual(episodes.shape, (16, 3, 8, 2))
        self.assertEqual(episodes.dtype, np.bool_)
        target, control = episodes[..., 0], episodes[..., 1]
        np.testing.assert_array_equal(
            target, np.broadcast_to(target[:, :1], target.shape)
        )
        # One common triple of draws is thresholded at either of the two rates.
        self.assertTrue(
            ((control[:, 1] == control[:, 0]) | (control[:, 1] == control[:, 2])).all()
        )
        counts = (target == control).sum(-1, dtype=np.int8)
        np.testing.assert_array_equal(sample["prior"], counts, strict=True)
        np.testing.assert_array_equal(past(16)["episodes"], episodes)

    def test_prior_and_root_weights(self):
        clean = np.array([31 / 32, 20 / 32]) ** 3
        p = np.outer(clean, clean) + np.outer(1 - clean, 1 - clean)
        agree = np.array([p.trace() / 2, p.mean(), p[0, 1]])
        np.testing.assert_allclose(self.exact["agreement"], agree)
        weights = np.array([agree**k * (1 - agree) ** (8 - k) for k in range(9)])
        post = weights / weights.sum(1, keepdims=True)
        np.testing.assert_allclose(self.exact["priorByCount"], post)
        self.assertEqual(post[0].argmax(), 2)
        self.assertEqual(post[8].argmax(), 0)
        self.assertEqual(plan.evidence(9), (1, 0, 0))
        with self.assertRaises(ValueError):
            plan.evidence(10)
        fixed = self.exact["fixed"]
        self.assertAlmostEqual(self.exact["rootHits"][9], np.mean(fixed[0]))
        # Pool first over matching earlier/current worlds, then independently
        # over calibration counts. Both describe the same Bayesian experiment.
        probability = np.array([comb(8, k) for k in range(9)]) * weights.mean(1)
        conditional = self.exact["rootHits"][:9]
        matched = np.asarray(self.exact["calibrated"])[np.arange(3), np.arange(3)]
        self.assertAlmostEqual(probability @ conditional, matched.mean())
        self.assertTrue(((0 <= matched) & (matched <= 32)).all())

    def test_exact_audit_and_tie_break(self):
        proof = verify(self.table)
        self.assertTrue(proof["verified"])
        np.testing.assert_array_equal(proof["rootHits"], self.exact["rootHits"])
        # With this history every final observation leaves all directions intact.
        # All feasible actions have the same value, so select action zero.
        state = (7, 0, 0, 0, 0, 0, 0)
        children = list(plan.children(state))
        self.assertGreater(len(children), 1)
        for _, a, b in children:
            for s in (a, b):
                self.assertEqual(self.table[0, s], (-1, (0,) * 6))
        self.assertEqual(self.table[0, state], (0, ()))
        altered = self.table.copy()
        altered[0, state] = (3, ())
        with self.assertRaises(ValueError):
            verify(altered)
        altered = self.table.copy()
        altered[0, children[0][1]] = (-1, (1,) * 6)
        with self.assertRaises(ValueError):
            verify(altered)

    def test_eight_distinct_reads_and_control_limit(self):
        old = [1, -1] * 16
        order = list(reversed(range(32)))
        for history in (0, 8, 9):
            calls = []

            def query(replica, site, calls=calls):
                value = -1 if (replica + site) % 3 else 1
                calls.append((site, replica, value))
                return value

            log, pred = joint(query, old, order, self.table, history)
            self.assertEqual(calls, log)
            self.assertEqual(len(log), 8)
            self.assertEqual(len({(s, r) for s, r, _ in log}), 8)
            controls = [(s, r) for s, r, _ in log if s >= 32]
            self.assertLessEqual(len(controls), 3)
            self.assertEqual(controls, [(32 + i, 0) for i in range(len(controls))])
            self.assertEqual(pred.shape, (32,))
            self.assertTrue(np.isin(pred, (-1, 1)).all())

        illegal = {(9, (0, 0, 0, 0, 0, i, 0)): (3, ()) for i in range(4)}
        probes = []
        with self.assertRaises(ValueError):
            joint(lambda r, s: probes.append((r, s)) or 1, old, order, illegal, 9)
        self.assertEqual(probes, [(0, 32), (0, 33), (0, 34)])
