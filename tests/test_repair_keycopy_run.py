import unittest

import numpy as np
import rtm_repair_keycopy_run as r
import torch


class Route(unittest.TestCase):
    def test_mapping(self):
        a = np.array([[1, 3, 5, 2, 12], [1, 1, 4, 3, 11]])
        row, x, y = r.mapping(a, 0, 14)
        np.testing.assert_array_equal(row, [0, 0, 0, 1])
        np.testing.assert_array_equal(x, [1, 2, 3, 1])
        np.testing.assert_array_equal(y, [9, 10, 11, 10])
        a[1, 3] = 8
        with self.assertRaises(ValueError):
            r.mapping(a, 0, 14)

    def test_copy(self):
        h = torch.randn(2, 14, 4)
        span = tuple(
            torch.tensor(v)
            for v in r.mapping(np.array([[1, 3, 5, 2, 12], [1, 1, 4, 3, 11]]), 1, 14)
        )
        for s in (0.5, 1.0, 1.5):
            y, trace = r.copy_states(h, span, s)
            self.assertTrue((trace[:, 2] < 1e-6).all())
            i, a, b = span
            torch.testing.assert_close(y[i, b], (1 - s) * h[i, b] + s * h[i, a])
            y[i, b] = h[i, b]
            torch.testing.assert_close(y, h)

    def test_stage(self):
        self.assertEqual(r.stage(18), r.stage(21))
        self.assertEqual(r.stage(17), r.stage(22))
        self.assertEqual(len({r.stage(i) for i in range(3, 21)}), 18)

    def test_token_lengths(self):
        from types import SimpleNamespace

        def tok(t, add_special_tokens):
            return SimpleNamespace(input_ids=list(t.encode("utf8")))

        tok.decode = lambda v: bytes(v).decode("utf8")
        prompts, pos, tags = r.encode(tok, [["갑", "abcde"]], [1], ["\n?"])
        a, n, b, k, end = pos[0]
        self.assertEqual(tok.decode(prompts[0][a : a + n]), "갑")
        self.assertEqual(tok.decode(prompts[0][b : b + k]), "abcde")
        self.assertEqual(tok.decode(prompts[0][end - k : end]), "    ?")
        self.assertEqual(tags.shape, (4,))
