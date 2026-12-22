"""Check exact recheck arithmetic on saved inputs and their group means."""

import unittest

import numpy as np
from test_repair_memofield_results import get
from test_repair_memopersistregret_results import same


class Effects(unittest.TestCase):
    def test_symmetric_split(self):
        y = get(7958)
        for k, v in get(7959).items():
            same(y[k], v)
        ok = get(7957)["eligible"]
        np.testing.assert_array_equal(ok[:, 1], ok[:, 0, ::-1])
        rate = get(7948)["rates"].mean()
        c, g, l, b = np.moveaxis(y["stats"], -1, 0)
        for a in [c, g, l]:
            same(a[:, 0], a[:, 1:].mean(1))
        same(c[:, :, 1], np.tile(rate * np.array([0.75, 0.5, 1]), (2, 1)))
        self.assertTrue((c + 1e-12 >= g + l).all())
        same(c * b, g - l)
        net = g - l
        same(net[:, 0], get(7952)["vsNone"][:, 0])
        same(y["terms"].sum(-1), net[..., 0] - net[..., 1])
