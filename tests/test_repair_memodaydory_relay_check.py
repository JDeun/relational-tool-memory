"""Hand-computed early answers and fallback decisions on synthetic pairs."""

import unittest

import numpy as np
from rtm_repair_memodaydory_relay_check import verify


def example():
    weak = np.nextafter(0.25, 0.0)
    # The last six columns give the two answers per route. A dash indicates
    # that the full method supplies the answer for that endpoint.
    cases = [
        (-0.5, 0.25, -0.25, "10 10 10 10 10 10"),
        (0.25, -0.25, 0.1, "0- 01 00 00 01 01"),
        (-0.25, -0.1, 0.25, "-1 11 01 11 11 11"),
        (weak, 0.4, -0.1, "1- 1- 1- 11 10 1-"),
        (-weak, 0.1, -0.33, "-0 -0 -0 00 00 -0"),
        (0.25, -weak, weak, "-- -- -- -- -- 01"),
        (-0.25, 0.15, 0.2, "-- -- -- -- -- 11"),
        (0.45, 0, -0.0, "-- -- -- -- -- --"),
        (-0.25, 0.12, -0.12, "-- -- -- -- -- --"),
        (weak, 0.1, -weak, "-- -- -- -- -- --"),
        (0.0, 0, 0.4, "-1 -1 -1 11 11 -1"),
        (-0.7, 0, -0.0, "-- -- -- -- -- 00"),
        (0.0, -0.4, 0.5, "01 01 01 01 01 01"),
    ]
    z = np.array([row[0] for row in cases], np.float64)
    o = np.array([row[1:3] for row in cases], np.float64)
    table = np.array(
        [[list(cell) for cell in row[3].split()] for row in cases]
    ).transpose(1, 0, 2)
    exits = table != "-"
    signs = np.tile(np.array([[[False, True]], [[True, False]]]), (1, len(cases), 1))
    full = np.where(signs, np.finfo(np.float32).smallest_subnormal, np.float32(-0.0))
    pred = np.where(exits, table == "1", signs[:, None])
    return [z, o, full, exits, pred]


class RelayCheck(unittest.TestCase):
    def test_threshold_and_transfer_rules(self):
        self.assertIs(verify(*example()), True)

    def test_every_flag_and_prediction(self):
        data = example()
        for field, message in ((3, "exit"), (4, "prediction")):
            for index in np.ndindex(data[field].shape):
                data[field][index] ^= True
                with (
                    self.subTest(field=field, index=index),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    verify(*data)
                data[field][index] ^= True

    def test_fallback_margins_used_only_for_nonexits(self):
        data = example()
        data[2][:, 0] = -1
        self.assertTrue(verify(*data))
        data[2][0, 7, 0] = 1
        with self.assertRaisesRegex(ValueError, "prediction"):
            verify(*data)

    def test_bad_dtype_shape_and_values(self):
        for i, value in enumerate(example()):
            for bad in (None, value.tolist(), value[:-1], value.astype(np.uint8)):
                data = example()
                data[i] = bad
                with self.subTest(i=i), self.assertRaises(ValueError):
                    verify(*data)
        for i in range(3):
            for bad in (np.nan, np.inf, -np.inf):
                data = example()
                data[i].flat[0] = bad
                with self.assertRaises(ValueError):
                    verify(*data)
        z, o, full, exits, pred = example()
        with self.assertRaises(ValueError):
            verify(z[:0], o[:0], full[:, :0], exits[:, :0], pred[:, :, :0])
