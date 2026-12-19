"""R1825. Verify blind substitution, residual encoding and event order."""

import unittest

import numpy as np
import rtm_trust_analog_residual as trial
import rtm_trust_analog_write_checks as source
import torch


class Residual(unittest.TestCase):
    def setUp(self):
        self.data = source.Analog()
        self.data.setUp()
        d = self.data
        self.args = (d.pair, trial.exp.episodes(d.pair, d.y), d.idx, d.dist)

    def test_vanish(self):
        masked = trial.assemble(*self.args, "masked")
        self.assertEqual(masked[:, :56].abs().max().item(), 0)
        torch.testing.assert_close(
            masked[:, 56:], trial.BASE(*self.args, "internal")[:, 56:]
        )

    def test_transformation(self):
        a = trial.assemble(*self.args, "internal")
        b = trial.assemble(*self.args, "damaged")
        self.assertTrue(torch.equal(a[:, 8:], b[:, 8:]))
        raw = trial.BASE(*self.args, "internal").numpy()
        base = trial.BASE(*self.args, "masked").numpy()
        for j in range(0, 56, 8):
            r = raw[:, j + 2]
            np.testing.assert_equal(a[:, j].numpy(), raw[:, j] - base[:, j])
            for i in (1, 3, 4, 5, 6):
                np.testing.assert_equal(a[:, j + i].numpy(), raw[:, j + i] * r)
            np.testing.assert_equal(a[:, j + 2].numpy(), r)
            np.testing.assert_equal(a[:, j + 7].numpy(), r * abs(r))
