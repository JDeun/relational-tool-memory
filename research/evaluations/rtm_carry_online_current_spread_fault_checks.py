"""R2674. Missing and constant contrasts suspend the entire interval family."""

import unittest

import numpy as np
import rtm_carry_online_current_spread_fault as run


class PhaseContrast(unittest.TestCase):
    def test_invalid_family(self):
        rows = {"a": {"mean": 1.0}, "b": {"mean": 0.0}}
        for v in (None, np.ones(4)):
            self.assertIsNone(run.simultaneous(rows, [np.arange(4), v]))
            self.assertTrue(all(r["bounds"] is None for r in rows.values()))

    def test_sign(self):
        rows = {"a": {"mean": 1.0}, "b": {"mean": -1.0}}
        a = np.arange(5) * 0.5
        self.assertGreater(run.simultaneous(rows, [a, -a]), 0.0)
        np.testing.assert_allclose(
            rows["a"]["bounds"], -np.array(rows["b"]["bounds"][::-1])
        )

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "empty environment"):
            run.prev.collapse(
                np.zeros((2, 256, 64)),
                np.zeros((256, 64), bool),
                [np.ones((4, 128))] * 2,
            )


if __name__ == "__main__":
    unittest.main()
