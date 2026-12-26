"""R823–826. Check authenticity and order invariance before showing labels."""

import unittest
from copy import deepcopy

import numpy as np
import rtm_pair_probe_trial as run


class Probe(unittest.TestCase):
    def test_binding(self):
        study, sealed = run.check.sources("803")
        with study.fresh_domains():
            run.check.trial.select_fixture(795)
            s, other = sealed["data"]["groups"]["795"][:2]
            for ordinal in (0, 1):
                self.assertTrue(run.check.open_record(s, s, ordinal))
                self.assertFalse(run.check.open_record(other, s, ordinal))
                changed = deepcopy(s)
                event = changed["donor"] if ordinal else changed["events"][0]
                packet = event["after"][1]
                packet["signature"] = "00" * 64
                with self.assertRaises(run.check.trial.ToolProtocolError):
                    run.check.open_record(changed, s, ordinal)

    def test_order(self):
        rng = np.random.default_rng(825)
        x = rng.uniform(size=(2, 32, 4, 16))
        train = rng.normal(size=(96, 4, 16))
        y = rng.standard_normal((96, 4))
        a = run.signed_choice(train, y, x)
        b = run.signed_choice(train, y, x[::-1])
        np.testing.assert_array_equal(a, b[..., ::-1])
        np.testing.assert_array_equal(run.signed_choice(train, y, x * 0), np.full_like(a, 0.5))

    def test_signed_direction(self):
        x = np.arange(1.0, 9.0).reshape(8, 1)
        inp = np.array([[[[8.0]]], [[[1.0]]]])
        np.testing.assert_array_equal(run.signed_choice(x, x[:, 0], inp), [[[1, 0]]])
        np.testing.assert_array_equal(run.signed_choice(x, -x[:, 0], inp), [[[0, 1]]])
