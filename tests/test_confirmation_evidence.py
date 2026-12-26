import unittest
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_evidence as m


class Prefix(unittest.TestCase):
    def test_archived_assignment(self):
        # Reassemble all four published allocations using the historical pairings.
        fit = m.readout.fit
        with np.load(fit.DEST) as z:
            old = z["testWeights"]
        for i in range(4):
            with (
                np.load(m.request.path(i)) as saved,
                np.load(m.request.pred.inputs.path(i)) as x,
            ):
                w = m.allocate(
                    saved["probability"], x["steps"][:, 5], (5336 + i) * 100 + 1
                )
            np.testing.assert_array_equal(w[:, 0] + w[:, 1], old[i, :, 4])
            np.testing.assert_array_equal(w[:, 2], old[i, :, 5])
            np.testing.assert_array_equal(w[:, 3], old[i, :, 0])

    def test_replay_a_prefix(self):
        pred = m.request.pred
        with (
            np.load(pred.inputs.path(0)) as d,
            np.load(pred.output(0)) as z,
            patch.object(m.factor.panel.ref, "panel", pred.inputs.panels.panel(0)),
        ):
            args = next(iter(m.factor.panel.ref.rows()))
            p, r, err = m.row(*args, d["steps"][0], d["flips"][0], z["first"][:, 0])
        with np.load(m.request.path(0)) as s, np.load(m.source.path(5336)) as e:
            np.testing.assert_array_equal(p, s["probability"][:, :, 0])
            np.testing.assert_array_equal(r[:2], e["logRatio"][:, :, 0])
        self.assertLess(err, 1e-10)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            m.allocate(np.zeros((2, 2, 256, 9)), np.full(256, 62), 1)
        self.assertEqual(m.SEEDS, (540001, 540002, 540003, 540004))
