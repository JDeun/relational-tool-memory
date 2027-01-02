import unittest

import numpy as np
import rtm_repair_memoprecise_data as p


class Evidence(unittest.TestCase):
    def test_capture(self):
        with self.assertRaises(ValueError):
            p.capture(
                [
                    (
                        "x",
                        ("f", "g"),
                        (max, min),
                        (1, 2, 3),
                        (2, 3, 4),
                        (3, 4, 5),
                        (0,) * 6,
                    )
                ]
            )

    def test_observations(self):
        data = p.report()[1]
        self.assertEqual(data["testKey"].shape, (64, 2, 2, 2, 2, 3, 57))
        self.assertEqual(data["repairedKey"].shape, (512, 3, 57))
        self.assertEqual(data["diagKey"].shape, (36, 3, 57))
        np.testing.assert_array_equal(data["diagKey"][..., :19], 0)
        self.assertTrue((abs(data["diagKey"][..., 19]) == 1).all())
        for name in ("Key", "Text"):
            np.testing.assert_array_equal(
                data["repaired" + name], data["repairedCheck" + name]
            )
        for k in ("testText", "testKey", "support"):
            a = data[k]
            for j in range(2):
                np.testing.assert_array_equal(a[j::4, j, 0], a[j::4, j, 1])
                np.testing.assert_array_equal(
                    a[1 - j :: 4, j, :, 0], a[1 - j :: 4, j, :, 1]
                )
        a = data["testKey"]
        np.testing.assert_allclose(
            a[:, 0, ..., 2, :], a[:, 1, ..., 2, :].swapaxes(1, 2), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            a[:, 0, ..., 0, :], a[:, 1, ..., 1, :].swapaxes(1, 2), rtol=0, atol=1e-12
        )

    def test_controls(self):
        self.assertEqual(len(set(p.controls())), 24)
