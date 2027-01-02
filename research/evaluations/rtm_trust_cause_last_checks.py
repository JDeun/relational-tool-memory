"""Direction agreement, neutral checks and reset at a later verification."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_last as trial


class LastCheckTests(unittest.TestCase):
    def test_agreement(self):
        q = np.array([0.2, 0.1, -0.1, -0.2, 0.0, 1e-12, 1.0, 1.0])
        x = np.array([0.1, -0.1, -0.1, 0.1, 0.1, 0.2, -1e-12, 0.0])
        got = trial.gate(q, x)
        np.testing.assert_array_equal(got["agree"], [1, 0, 1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(got["oppose"], [0, 1, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(got["any"], [1, 1, 1, 1, 0, 0, 1, 1])
        for k, v in trial.gate(-q, -x).items():
            np.testing.assert_array_equal(got[k], v)

    def test_latest_only(self):
        steps = np.arange(3, 64, 8)

        def read(first, prior, rows, ledger, error, rates):
            return np.cumsum([ledger.get(i, 0) for i in rows])[None]

        rows = list(range(64))
        ledger = dict.fromkeys(steps, 1)
        ref = read(None, None, rows, ledger, None, None)[0]
        with patch.object(trial.panel.source.age, "filter_age", read):
            latest, removed = trial.replay(
                (None, None, rows, None), ledger, None, ref, verify=True
            )
        np.testing.assert_array_equal(removed, (ref - 1).clip(min=0))
        self.assertTrue((latest[:3] == -1).all())
        np.testing.assert_array_equal(latest[steps], steps)
