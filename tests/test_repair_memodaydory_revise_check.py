"""Hand-computed revisions distinguishing agreement from sign stability."""

import unittest

import numpy as np
from rtm_repair_memodaydory_revise_check import verify


def example():
    below = np.nextafter(0.25, 0.0)
    # Each triple is (relation, first, second). The three answer pairs
    # are the expected early decisions. Dashes defer to full margins.
    rows = [
        ((0.25, 0.25, -0.25), (-0.25, 0.1, -0.1), "10 -- 10"),
        ((0.25, 0.25, -0.2), (0.5, -0.1, -0.4), "10 10 --"),
        ((0.25, 0.5, 0.1), (-0.5, -0.5, 0.1), "10 -0 --"),
        ((-0.25, -0.5, 0.1), (-0.0, -0.5, 0.1), "00 0- 00"),
        ((0.1, 0.5, -0.1), (0.3, 0.5, -0.1), "1- 1- 1-"),
        ((-0.35, 0.0, -0.0), (0.25, 0.3, 0.4), "-- -- --"),
        ((-0.25, -0.1, 0.25), (-0.4, -0.25, 0.5), "11 -1 11"),
        ((-0.25, 0.45, -0.6), (0.25, 0.45, -0.6), "10 10 10"),
        ((below, below, -0.25), (below, below, -0.25), "-0 -- --"),
        ((0.5, 0.2, -0.25), (0.0, 0.4, -0.4), "10 10 -0"),
    ]
    variants = np.array([[a, b, a] for a, b, _ in rows], np.float64).transpose(1, 0, 2)
    # Only the final revision changes the source of pair 7 and vetoes
    # the early decision at pair 8.
    variants[2, 7] = [0.5, 0.25, 0]
    variants[2, 8] = [0.5, -0.25, 0.25]
    table = np.array(
        [[list(pair) for pair in s.split()] for _, _, s in rows]
    ).transpose(1, 0, 2)
    stop = table != "-"
    fallback = np.tile(np.array([[[False, True]], [[True, False]]]), (1, len(rows), 1))
    full = np.where(fallback, np.finfo(np.float32).smallest_subnormal, np.float32(-0.0))
    pred = np.where(stop, table == "1", fallback[:, None])
    return [variants[..., 0], variants[..., 1:], stop, pred, full]


class ReviseCheck(unittest.TestCase):
    def test_sign_stability_vs_changed_source(self):
        z, o, stop, pred, full = example()
        self.assertIs(verify(z, o, stop, pred, full), True)
        self.assertTrue(
            verify(z, o[..., ::-1], stop[..., ::-1], pred[..., ::-1], full[..., ::-1])
        )
        self.assertTrue(verify(z[[0, 2, 1]], o[[0, 2, 1]], stop, pred, full))

    def test_threshold_and_ignored_fallback(self):
        data = example()
        data[-1][:, 7] = 0
        self.assertTrue(verify(*data))
        data[1][0, 0, 0] = np.nextafter(0.25, 0.0)
        with self.assertRaises(ValueError):
            verify(*data)

    def test_every_exit_and_prediction(self):
        data = example()
        for field, message in ((2, "stop"), (3, "prediction")):
            for index in np.ndindex(data[field].shape):
                data[field][index] ^= True
                with (
                    self.subTest(field=field, index=index),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    verify(*data)
                data[field][index] ^= True

    def test_malformed_inputs(self):
        for i, value in enumerate(example()):
            for bad in (None, value.tolist(), value[:-1], value.astype(np.int8)):
                data = example()
                data[i] = bad
                with self.subTest(index=i), self.assertRaises(ValueError):
                    verify(*data)
        for i in (0, 1, 4):
            for bad in (np.nan, np.inf, -np.inf):
                data = example()
                data[i].flat[-1] = bad
                with self.assertRaises(ValueError):
                    verify(*data)
        z, o, stop, pred, full = example()
        with self.assertRaises(ValueError):
            verify(z[:0], o[:0], stop, pred, full)
        with self.assertRaises(ValueError):
            verify(z[:, :0], o[:, :0], stop[:, :0], pred[:, :, :0], full[:, :0])
