import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_apibind_policy as p


class Frozen(unittest.TestCase):
    def test_fixed(self):
        with self.assertRaises(ValueError):
            p.freeze(None, [{}, {}], np.array([1, 2]))

    def test_shift(self):
        with patch.object(p.base, "fit", return_value={"selected": 2}) as fit:
            with self.assertRaises(ValueError):
                p.freeze(np.ones((320, 5)), [{}, {}], np.array([1, 1]))
            self.assertEqual(fit.call_args.args[0].shape, (64, 4))

    def test_calibration_rows(self):
        y = np.zeros((160, 2, 9), int)
        z = np.ones((128, 2, 2, 6), int)
        with (
            patch.object(p.base, "fit", return_value={"selected": 1, "votes": y}),
            patch.object(p.budget, "bind", return_value=(z, np.arange(128))),
            patch.object(p.base.old, "checks", side_effect=[np.zeros(6), np.ones(6)]),
        ):
            d = p.freeze(np.ones((320, 5)), [{}, {}], np.ones(2, int))
            self.assertEqual(d["votes"].shape, (2, 128, 2, 2, 6))
            self.assertEqual(d["passed"].tolist(), [True, False])
