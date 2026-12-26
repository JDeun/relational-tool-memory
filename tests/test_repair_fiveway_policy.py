import unittest

import numpy as np
import rtm_repair_fiveway_policy as p


class Aligned(unittest.TestCase):
    def test_shared_regime(self):
        for n, src in p.PANELS[:4]:
            state, calls = p.inspections(n)
            self.assertEqual(state.shape, p.base.PATH)
            self.assertTrue(np.isin(state, range(4)).all())
            self.assertTrue(np.isin(calls, range(3)).all())
        with self.assertRaises(ValueError):
            p.bank({}, {}, 2)

    def test_columns(self):
        n, src = p.PANELS[3]
        x = p.bank(p.io.load(src.DEST, p.PINS[n]), p.get_raw(n, src, 0), 1)
        old = p.io.load(p.fourth.DEST, p.PINS[7273])["raw"][0]
        np.testing.assert_array_equal(
            x[..., 0], np.broadcast_to(old[0, :, 0], (4, 128))
        )
        np.testing.assert_array_equal(x[..., 1], old[1:5, :, 0])
        np.testing.assert_array_equal(x[..., 2], old[5:9, :, 0])
        np.testing.assert_array_equal(x[..., 3], old[5:9, :, 82])
        np.testing.assert_array_equal(x[..., 4:], old[5:9, :, 1:82])
