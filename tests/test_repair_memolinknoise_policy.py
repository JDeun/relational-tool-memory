import unittest

import numpy as np
from rtm_repair_memolinknoise_policy import noise, run


class Access(unittest.TestCase):
    def test_common(self):
        c, cal, err = noise(41)
        mask = c == 1
        np.testing.assert_array_equal(cal[mask, :, 0], cal[mask, :, 1])
        np.testing.assert_array_equal(err[mask, 0], err[mask, 1])
        self.assertTrue((err[~mask, 0] != err[~mask, 1]).any())

    def test_exact(self):
        def fake(a, b, c, ask):
            q = np.array([[2] * 6, [3] * 6, [5, 0, 6, 4, 1, 4]])[:, None]
            ans = [ask(i, x) for i, x in enumerate(q)]
            return {"probe": np.moveaxis(q, 0, 2), "answer": np.stack(ans, -1)}

        x = np.zeros((1, 5), int)
        h = run(x, x, x, x, np.ones((1, 2), int), fake)
        np.testing.assert_array_equal(h["answer"][..., 0:2], 1)
        np.testing.assert_array_equal(h["answer"][..., 2], 0)
        np.testing.assert_array_equal(x, 0)

    def test_no_early_read(self):
        x = np.zeros((1, 5), int)
        with self.assertRaises(ValueError):
            run(
                x,
                x,
                x,
                x,
                np.ones((1, 2), int),
                lambda a, b, c, ask: ask(0, np.full((1, 6), 5)),
            )
