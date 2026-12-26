"""Prospective peer trial controls, fixture isolation and timing."""

import unittest

import numpy as np
import rtm_notice_peer_trial as trial


class PeerTrialChecks(unittest.TestCase):
    def test_isolation(self):
        provider = trial.trial
        old = provider.SPLITS, provider.FIXTURES, provider.witnesses, provider.fixture
        with trial.fresh_domains():
            for version in trial.study.RUNS:
                fixture = provider.select_fixture(version)
                self.assertEqual(fixture.tools, provider.TOOLS)
                for split in provider.SPLITS:
                    self.assertIn(split, provider.scope_name(split, 0))
                    self.assertIn(split, provider.domain(split))
                    self.assertNotIn(split, old[0])
            self.assertEqual(provider.SPLITS, trial.SPLITS)
        self.assertEqual(old, (provider.SPLITS, provider.FIXTURES, provider.witnesses, provider.fixture))

    def test_assignment(self):
        order, swap, u, t, rates = trial.assignments()
        self.assertEqual(set(-t[:, 0]), set(range(2, 7)))
        np.testing.assert_array_equal(order[:512], order[512:])
        np.testing.assert_array_equal(swap[:512], ~swap[512:])
        np.testing.assert_array_equal(u[:512], u[512:])
        np.testing.assert_array_equal(t[:512], t[512:])
        self.assertTrue(np.all((t == 0).sum(1) == 1))
        self.assertTrue(np.all(rates["drop"] + rates["recovery"] == 1))
        np.testing.assert_array_equal(rates["mixed"], [0.85, 0.85, 0.15, 0.15])

    def test_concurrent_evidence(self):
        rng = np.random.default_rng(80302)
        x = rng.random((4, 8, 4, 8))
        end = rng.random((4, 8, 4))
        policy = trial.peers.beliefs
        pred = policy(x, end, tempered=True, conditional=True)
        x[:, :, 0] = 0.5
        x[:, :, :, 3:] = 1
        end[:, 5:] = 0
        alt = policy(x, end, tempered=True, conditional=True)
        for k in pred:
            np.testing.assert_array_equal(pred[k][:, :6, 0, :3], alt[k][:, :6, 0, :3])


if __name__ == "__main__":
    unittest.main()
