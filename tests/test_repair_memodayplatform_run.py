import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodayplatform_run as live


class FixedRowTest(unittest.TestCase):
    def test_no_choice_after_writing(self):
        tail = SimpleNamespace(net="m")

        def trace(tail, tok, i, bit, pairs, arm, batch, device, *, prepare_fn, prompts):
            self.assertEqual(bit, 0)
            self.assertIs(prompts, live.text)
            return prepare_fn(tail, tok, i, bit, arm, device)

        def prefix(tok, i, choice=None):
            return [7, 6, 8 if choice is None else 7 - choice], (0, 1), 2

        with (
            patch.object(live, "policy", trace),
            patch.object(live.text, "prefix", prefix),
            patch.object(
                live,
                "prefill",
                side_effect=lambda net, ids, writes, dest: (ids.tolist(), writes),
            ),
        ):

            def call(k):
                return live.dispatch(
                    tail, None, 0, k, None, 1, np.array([0, 1, 1]), "cpu"
                )

            self.assertEqual(call(1)[0][1], [(0, 1)])
            for k in (2, 3, 7):
                self.assertEqual(call(k)[0][1], [(0, 1), (1, 0)])
            self.assertEqual(call(4)[0], ([[7, 6, 6], [7, 6, 7]], []))
            self.assertEqual(call(5)[0], ([[7, 6, 8], [7, 6, 8]], []))
            self.assertEqual(call(6)[0][1], [(0, 1)])

    def test_direct(self):
        pairs = np.tile([5, 4], (4, 1))
        result = live.dispatch(None, None, 0, 0, pairs, 1, None, "cpu")
        np.testing.assert_array_equal(result["pred"], 4)
        self.assertEqual(result["tokens"], 0)
