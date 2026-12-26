import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_horizon as m


class Duration(unittest.TestCase):
    def test_equal_evidence(self):
        for cls, expected in [(m.Study, 0.45), (m.Short, 0.65), (m.m.Study, 0.25)]:
            x = object.__new__(cls)
            x.flat = np.zeros((2, 2, 2, 4, 3, 2))
            x.log = np.zeros_like(x.flat)
            x.duration = np.zeros_like(x.flat[0])
            x.flat[:, 1, 0, 1, 2, 1] = [0.4, 0.8]
            args = (
                0,
                np.array([1]),
                np.array([2]),
                np.array([1]),
                np.array([0.1]),
                np.array([0.5]),
            )
            np.testing.assert_allclose(x.endpoint(*args), [expected])
            x.duration[1, 0, 1, 2, 1] = 1000.0
            np.testing.assert_allclose(
                x.endpoint(*args), [0.25 if cls == m.m.Study else 0.65]
            )

    def test_no_peer_exception(self):
        ref = {"means": [0.1, 0.2], "byEnvironment": [[0.1], [0.1]]}
        out = {
            "pass": True,
            "means": [0.3],
            "byEnvironment": [[0.2], [0.4]],
            "externalMax": 0.2,
        }
        m.compare(out, ref, ref, {"means": [0.3]})
        self.assertFalse(out["pass"])
        np.testing.assert_allclose(out["environmentChange"], [0.1, 0.3])
        with self.assertRaises(ValueError):
            m.path(5557)
