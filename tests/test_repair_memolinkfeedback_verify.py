import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memolinkfeedback_verify as p


class Verify(unittest.TestCase):
    def test_missing_raw(self):
        with (
            patch.dict(p.PINS, {8176: "invalid"}),
            patch.object(p.io, "load", side_effect=ValueError("bad hash")) as reader,
            self.assertRaisesRegex(ValueError, "bad hash"),
        ):
            p.report()
        reader.assert_called_once_with(p.p.DEST, "invalid")

    def test_half_switch_on_zero_both_directions(self):
        mask = np.arange(512) % 2
        bounds = np.array([[1, 4, 5], [1, 4, 5]])
        history = np.zeros(512, dtype=np.int64)
        changed = p.types_after_shift(history, [0, 1], bounds, mask)
        np.testing.assert_array_equal(changed[:6], [0, 0, 1, 0, 1, 0])
        np.testing.assert_array_equal(changed[256:262], [1, 0, 1, 0, 0, 1])
        np.testing.assert_array_equal(history, 0)
