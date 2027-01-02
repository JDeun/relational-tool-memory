"""Synthetic report-only fixtures for the independent relay policy audit."""

import json
import unittest
from fractions import Fraction
from itertools import product

import numpy as np
from rtm_repair_memodaydory_epochpolicy import _choices, verify


def _fixture():
    # Factor the two-report likelihood, integrating over the first state
    # separately when the reset breaks the dependency between states.
    events = list(product((0, 1), (0, 1), (-1, 1), (-1, 1), range(7)))
    decisions = []
    for high, reset, x, y, k in events:

        def choose(boundary, belief, x=x, y=y, k=k):
            def likelihood(sign):
                joint = 0
                for p, weight in (
                    (Fraction(15, 16), belief),
                    (Fraction(10, 16), 1 - belief),
                ):
                    a = p if x == sign else 1 - p
                    if boundary:
                        a = (1 + 2 * (p if x == 1 else 1 - p)) / 4
                    b = p if y == sign else 1 - p
                    joint += weight * p**k * (1 - p) ** (6 - k) * a * b
                return joint

            return 1 if 3 * likelihood(1) >= likelihood(-1) else -1

        soft = Fraction(1 + 2 * high, 4)
        decisions.append(
            (
                1,
                choose(0, soft),
                choose(reset, high),
                choose(reset, Fraction(1, 2)),
                choose(reset, soft),
            )
        )
    decision = np.array(decisions, np.int64).T
    rollback = decision.reshape(5, 2, 2, -1)[:, :, ::-1, :].reshape(decision.shape)
    return {
        "events": np.array(events, np.int64),
        "decision": decision,
        "repaired": decision.copy(),
        "rollback": rollback.copy(),
    }


class EpochPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = _fixture()

    def test_boundary_and_historical_reliability(self):
        # Two opposite reports without a reset cancel exactly for either p.
        for high, k in product((0, 1), range(7)):
            self.assertEqual(_choices((high, 0, 1, -1, k)), (1, 1, 1, 1, 1))
        # With reset the first report informs reliability but not final A
        # directly. At k=5 the soft historical prior changes the MAP sign.
        self.assertEqual(_choices((0, 1, 1, -1, 5)), (1, 1, 1, -1, 1))
        self.assertEqual(_choices((1, 1, 1, -1, 5)), (1, 1, -1, -1, -1))
        self.assertEqual(_choices((1, 1, 1, -1, 0)), (1, 1, -1, 1, 1))

    def test_posterior_and_revision(self):
        result = json.loads(json.dumps(verify(self.fixture)))
        self.assertTrue(result["reproduced"] and result["restored"])
        self.assertEqual(result["events"], 112)
        self.assertEqual(result["policies"], 5)
        with self.assertRaises(ValueError):
            verify(dict(self.fixture, rollback=self.fixture["decision"]))

    def test_reject_altered_policy_and_events(self):
        for name, original in self.fixture.items():
            with self.subTest(name=name):
                altered = original.copy()
                altered.flat[-1] = 0
                for value in (altered, original.T, original.astype(np.int32)):
                    with self.assertRaises(ValueError):
                        verify({**self.fixture, name: value})
                with self.assertRaises(ValueError):
                    verify({k: v for k, v in self.fixture.items() if k != name})
        with self.assertRaises(ValueError):
            verify(dict(self.fixture, events=self.fixture["events"][::-1]))
