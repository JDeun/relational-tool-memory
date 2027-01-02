import unittest

import numpy as np
from rtm_repair_memodayhardgap_verify import panel_check, verify


class PairedGapVerification(unittest.TestCase):
    def test_direct_gap_and_omissions(self):
        values = np.full((2, 5, 2, 3, 4), 10, np.uint8)
        values[1, 1, 0, :, 0] = 14
        values[1, 2, 0, :, 1] = 16
        values[1, 3, 0, :, 2] = 8
        result = panel_check(values, 5, 40)
        np.testing.assert_array_equal(result["gap"][1, 0], [-4, -6, 2, 0])
        np.testing.assert_allclose(
            result["drop"][1, 0, 0], [0, -16 / 3, -16 / 3, -16 / 3]
        )
        np.testing.assert_array_equal(result["lowestDrop"], [[0, 0], [-8, 0]])
        np.testing.assert_array_equal(result["drop"].mean(-1), result["gap"])

    def test_resample_raw_pairs_before_selecting_best(self):
        rng = np.random.default_rng(94)
        data = rng.integers(33, size=(2, 5, 2, 4, 6))
        audit = panel_check(data, 958202, 128)
        second = np.random.default_rng(958202)
        histories = second.integers(4, size=(128, 4))
        cases = second.integers(6, size=(128, 6))
        values = np.stack(
            [
                data[..., h, :][..., c].sum(-1).mean(-1)
                for h, c in zip(histories, cases, strict=True)
            ],
            axis=-1,
        )
        gaps = (values[:, :1] - values[:, 1:]).swapaxes(1, 2)
        np.testing.assert_array_equal(audit["draws"], gaps)
        strongest = values[:, 0] - values[:, 1:].max(1)
        np.testing.assert_allclose(
            audit["bestBounds"],
            np.quantile(strongest, [0.025, 0.975], axis=-1).transpose(1, 2, 0),
        )
        self.assertFalse(np.allclose(audit["bestBounds"], audit["bounds"].min(-2)))

    def test_bad_layout_or_nonfinite(self):
        bad = np.zeros((2, 5, 2, 4, 3))
        bad[0, 1, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            panel_check(bad, 4)
        with self.assertRaises(ValueError):
            panel_check(bad[..., :1], 4)
        with self.assertRaises(ValueError):
            verify(bad, {})
