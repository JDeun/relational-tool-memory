"""Replication and axis checks on synthetic trajectories."""

import unittest

import numpy as np
import rtm_repair_replica_run as run
import rtm_repair_replica_score as score
import rtm_repair_replica_stream as stream
import rtm_repair_replica_uncertainty as unc
from rtm_repair_tied_score import tests as compare


class ReplicaProtocol(unittest.TestCase):
    def test_rewrite_and_side(self):
        d = {"mass": np.full((2, 2), 0.5), "delta": np.tile([0.2, -0.2], (2, 1))}
        v = {"part": np.array([[0.1, 0.3], [-0.1, -0.3]]), "reverse": np.array([1, 0])}
        z = stream.simulate(d, v)
        self.assertEqual(z["observed"].shape, (7, 2, 16, 720, 2))
        np.testing.assert_array_equal(z["offered"].sum(-1), 360)
        np.testing.assert_array_equal(z["observed"][5], z["observed"][6])
        np.testing.assert_array_equal(z["coin"][5], z["coin"][6])
        np.testing.assert_array_equal(z["replacement"][0], ~z["replacement"][1])
        for i in range(2):
            flip = ~z["replacement"][i]
            d = z["damage"][i + 5]
            np.testing.assert_array_equal(d[:, :, flip], z["event"][:, :, flip])
            self.assertTrue((d != z["event"]).any())
        for row in z["ticket"].reshape(-1, 48):
            np.testing.assert_array_equal(np.sort(row), np.arange(48))

    def test_scenario_sensitive(self):
        r = np.random.default_rng(6596)
        d = r.normal(size=(7, 2, 16, 720))
        a = r.choice([-1, 0, 1], size=(3, 1, *d.shape))
        np.testing.assert_allclose(
            score.measure(a, d),
            (0.61375 + 0.21375 * a * d).mean(-1),
            atol=1e-14,
            rtol=0,
        )
        p = r.random((2, 2, 3, 35, 7, 2, 16))
        center, _, _ = unc.bootstrap(p)
        avg = p.mean((-1, -2))
        target = avg[:, :, 2, 0] - avg[:, :, :, 2:31].max((2, 3))
        np.testing.assert_allclose(center[:, 5], target.mean(1), atol=1e-12)
        gate = compare(p.mean(-1)[..., :5, :], np.ones((2, 2)) * 0.46, main=2)
        np.testing.assert_allclose(
            gate["delta"].mean((1, 3)), center[:, 0, :5], atol=1e-12
        )

    def test_evidence_fingerprint(self):
        raw = {
            k: np.arange(12).reshape(3, 4)
            for k in ("ticket", "observed", "gate", "weight")
        }
        h = run.trace_digest(raw)
        self.assertEqual(
            h, run.trace_digest({k: np.asfortranarray(v) for k, v in raw.items()})
        )
        for field, v in raw.items():
            for new in (v + 1, v.reshape(4, 3), v.astype(float)):
                self.assertNotEqual(h, run.trace_digest({**raw, field: new}))
