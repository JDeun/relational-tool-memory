"""Test correspondence between selected contexts, paired forecasts and token layout."""

import unittest

import numpy as np
import rtm_carry_probe_paraphrase as run


class Transfer(unittest.TestCase):
    def test_length_identity(self):
        positions = np.array([[[12, 16]] * 3, [[3, 7]] * 3])
        tokens = np.zeros((2, 3, 33), int)
        tokens[0, :, 2] = [4, 5, 6]
        tokens[1, :, 22] = [4, 5, 6]
        run.check_tokens(tokens, positions)
        tokens[0, 0, 25] = 3
        with self.assertRaises(AssertionError):
            run.check_tokens(tokens, positions)

    def test_all_selections(self):
        p = np.arange(2 * 2 * 3 * 2 * 4).reshape(2, 2, 3, 2, 4)
        d = np.array([[1, -1, 0, -1], [0, 0, 1, -1]])
        rows = run.selections(p, d)
        self.assertEqual(len(rows), 12)
        for i, frame in enumerate(run.FRAMES):
            for j, kind in enumerate(run.KINDS):
                for r, t in np.ndindex(d.shape):
                    for name, offset in (
                        ("same", d[r, t]),
                        ("reverse", -d[r, t]),
                        ("neutral", 0),
                    ):
                        self.assertEqual(
                            rows[f"{frame}_{kind}_{name}"][r, t],
                            p[i, j, 1 + offset, r, t],
                        )
        with self.assertRaises(AssertionError):
            run.selections(p, d + 1)
