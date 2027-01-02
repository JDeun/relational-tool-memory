import unittest

import numpy as np
import rtm_repair_memodaydory_marshwarbler as m


class Adapt(unittest.TestCase):
    def test_no_obs(self):
        x, b = m.adapt(m.w.REVERSE, np.ones((0, 16)))
        np.testing.assert_allclose(b, [0.5, 1 / 3, 1 / 3])
        np.testing.assert_allclose(x["pool"], (m.w.REVERSE + 2 * m.w.UNIFORM) / 3)

    def test_uniform_reports(self):
        a = np.full((16, 16), 1 / 16)
        x, b = m.adapt(m.w.SAME, a)
        np.testing.assert_allclose(b, [0.5, 1 / 3, 1 / 3])
        np.testing.assert_allclose(x["fit"], m.w.UNIFORM)
