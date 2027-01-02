import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaybulletin_run as run
from test_repair_memodayplatform_text import Tokenizer


class Serving(unittest.TestCase):
    def test_controls(self):
        indices = [run.arithmetic_index(i) for i in range(64)]
        self.assertEqual(sorted(indices), list(range(64)))
        for i, j in enumerate(indices):
            self.assertEqual(i % 2, (j // 8) % 2)
        scores = np.array([[[3.0, 2.0], [2.0, 3.0]]])
        self.assertEqual(run.decide(scores, 2.0), 0)
        self.assertEqual(run.decide(scores, 1.9), 1)

    def test_memo_invalidation_and_arms(self):
        obs = {
            "questions": ["Q?"],
            "reports": np.array([[["a", "b"], ["c", "b"], ["a", "d"], ["c", "d"]]]),
            "display": np.zeros((1, 4), int),
        }
        tok = Tokenizer()
        cache = SimpleNamespace(layers=[], get_seq_length=lambda: 7)
        with (
            patch.object(run.torch, "cuda") as gpu,
            patch.object(run, "prepare", return_value=(cache, 7)) as setup,
            patch.object(run, "read", return_value=(np.zeros((1, 2, 2)), 11)),
        ):
            gpu.memory_allocated.return_value = 1
            gpu.max_memory_allocated.return_value = 2
            gpu.max_memory_reserved.return_value = 2
            for k, f in enumerate(
                ([1] * 4, [1, 0, 1, 0], [2, 1, 1, 1], [2, 1, 1, 1], [2, 1, 1, 1])
            ):
                setup.reset_mock()
                out = run.series(None, tok, 0, k, obs, 1, -1.0, "cpu")
                np.testing.assert_array_equal(out["forwards"], f)
                np.testing.assert_array_equal(out["timedPred"], 1)
                self.assertEqual(out["timedScores"].shape, (4, 2, 2))
                self.assertEqual(setup.call_count, int(k >= 2))
            memo = {}

            def lookup(b):
                return run.request(None, tok, 0, 1, obs, b, 0, None, memo, "cpu")[2]

            self.assertEqual([lookup(1), lookup(1), lookup(0)], [1, 0, 1])
            obs["questions"][0] = "Different?"
            self.assertEqual(lookup(1), 1)
