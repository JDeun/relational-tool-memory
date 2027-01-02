import unittest

import numpy as np
import rtm_repair_memogapcheck_policy as p
from test_repair_memoagreecheck_policy import p as source
from test_repair_memoagreecheck_policy import synthetic


def sample():
    d, x, m = synthetic()
    a = source.decode(d, x, m)
    h = {k: np.stack([v, v]) for k, v in a.items()}
    return p.public(d, np.arange(128) // 8, h, [x, x]), d, x, a


class Route(unittest.TestCase):
    def test_order(self):
        h, _, _, a = sample()
        np.testing.assert_equal(h["actions"][0, :, 0, :, 0], a["actions"][:, 0, :, 7])
        np.testing.assert_equal(h["actions"][0, :, 1:, :, 0], a["actions"][..., 0])
        np.testing.assert_equal(h["gate"][:, 0], h["gate"][:, 1])

    def test_ends(self):
        order = np.tile(np.arange(128), 64)
        audit = np.ones((32, 32), bool)
        x = p.route(audit, order, 0, np.zeros(128))
        y = p.route(audit, order, 256, np.ones(128))
        np.testing.assert_equal(x[:, 0], 1)
        np.testing.assert_equal(y[:, 0], 0)
        np.testing.assert_equal(x[:, 1:], y[:, 1:])
