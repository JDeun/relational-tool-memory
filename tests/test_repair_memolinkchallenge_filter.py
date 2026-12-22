"""R8155 synthetic decision trees over the 32 possible current worlds."""

import unittest

import numpy as np
from rtm_repair_memolinkchallenge_filter import infer
from test_repair_memolinkexpand_filter import BITS, best, outcomes


def reference_prior(n, arm):
    rates = np.array([1 / 8, 7 / 8])
    weights = rates**n * (1 - rates) ** (8 - n)
    weights /= weights.sum()
    chance = [
        weights @ (0.75 * rates + 0.25 * (1 - rates)),
        weights @ rates,
        0.5,
        0.25,
        None,
        0.0,
        0.5,
    ][arm]
    if arm == 4:
        return np.full(8, 0.125)
    closed = np.array([0.25, 0, 0, 0.25, 0, 0.5, 0, 0])
    return closed * (1 - chance) + chance * (closed == 0) / 5


def replay(p, world, n, arm):
    prior = reference_prior(n, arm)
    consistent = (BITS[:, 2:4] == BITS[world, 2:4]).all(1)

    def mass():
        joint = np.outer(p, prior).ravel() * consistent
        if not joint.any():
            joint = np.repeat(p, 8) * consistent
        return joint / joint.sum()

    joint = mass()
    options = [0, 1, 4]
    scores = []
    for q in options:
        success = sum(outcomes(joint * (BITS[:, q] == a)).max(1) for a in (0, 1))
        scores.append(success @ np.array([0.5, 1 / 6, 1 / 6, 1 / 6]))
    action = 4 if arm == 6 else options[best(np.array(scores))]
    consistent &= BITS[:, action] == BITS[world, action]
    posterior = mass()
    states = [best(row) for row in outcomes(posterior)]
    novel = not consistent.reshape(4, 8)[:, [0, 3, 5]].any()
    return prior, action, posterior.reshape(4, 8).sum(0), states, novel


class TestLinkChallenge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob = np.random.default_rng(149).dirichlet(np.ones(4), size=8192)
        cls.prob[:32] = 0.25
        cls.count = np.arange(8192) % 9
        cls.worlds = BITS[np.arange(8192) % 32]
        cls.calls = []

        def reveal(step, choice):
            if step != len(cls.calls) or choice.shape != (8192, 7):
                raise AssertionError("Expected a single batch per step")
            cls.calls.append(choice.copy())
            return np.take_along_axis(cls.worlds, choice, axis=1)

        cls.x = infer(cls.prob, cls.count, reveal)

    def test_exhaustive_worlds(self):
        x = self.x
        for i, arm in np.ndindex(64, 7):
            prior, action, posterior, states, novel = replay(
                self.prob[i], i % 32, self.count[i], arm
            )
            np.testing.assert_allclose(x["prior"][i, arm], prior, rtol=0, atol=1e-14)
            self.assertEqual(x["probe"][i, arm, 2], action)
            np.testing.assert_allclose(
                x["posterior"][i, arm], posterior, rtol=0, atol=1e-14
            )
            self.assertEqual(x["current"][i, arm], states[0])
            np.testing.assert_array_equal(x["future"][i, arm], states[1:])
            self.assertEqual(x["novel"][i, arm], novel)

    def test_fixed_checks_and_contradictions(self):
        x = self.x
        self.assertEqual(len(self.calls), 3)
        np.testing.assert_array_equal(x["probe"], np.stack(self.calls, axis=2))
        np.testing.assert_array_equal(x["probe"][:, :, 0], 2)
        np.testing.assert_array_equal(x["probe"][:, :, 1], 3)
        self.assertTrue(np.isin(x["probe"][:, :, 2], (0, 1, 4)).all())
        np.testing.assert_array_equal(x["probe"][:, 6, 2], 4)
        np.testing.assert_array_equal(
            x["answer"], self.worlds[np.arange(8192)[:, None, None], x["probe"]]
        )
        np.testing.assert_array_equal(
            x["posterior"][:, 6], np.eye(8)[np.arange(8192) % 8]
        )
        inconsistent = self.worlds[:, 2:4].all(1)
        self.assertTrue(x["novel"][inconsistent].all())
        np.testing.assert_array_equal(x["posterior"][inconsistent, 5, :6], 0)
        np.testing.assert_allclose(x["posterior"].sum(-1), 1, rtol=0, atol=1e-14)

    def test_history_and_last_reply_boundaries(self):
        def reveal(step, q):
            return np.take_along_axis(self.worlds, q, axis=1) ^ (step == 2)

        changed = infer(self.prob, self.count, reveal)
        np.testing.assert_array_equal(changed["probe"], self.x["probe"])
        self.assertTrue((changed["posterior"][:, 6] != self.x["posterior"][:, 6]).any())
        prior = self.x["prior"]
        np.testing.assert_array_equal(
            prior[self.count == 4, 0], prior[self.count == 4, 2]
        )
        np.testing.assert_allclose(
            prior[:, 0], (prior[:, 1] + prior[:, 2]) / 2, rtol=0, atol=1e-14
        )

    def test_reject_invalid_inputs(self):
        for count in (self.count + 1, self.count - 1, self.count.astype(float)):
            with self.assertRaises(ValueError):
                infer(self.prob, count, None)
        with self.assertRaises(ValueError):
            infer(self.prob, self.count, lambda t, q: np.full_like(q, 2))
        with self.assertRaises(ValueError):
            infer(self.prob + 1, self.count, None)
